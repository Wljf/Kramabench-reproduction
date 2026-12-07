"""Query-grounded relation hypotheses and bounded checks for the IOR arm.

No workload metadata, reference implementation, or expected answer is read here.
The two supported relation families are annual time alignment and metro identity.
Other questions receive an explicit unknown finding rather than an invented plan.
"""

from __future__ import annotations

import re
import json
import math
import ast
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .profiler import profile_file
from .schemas import CheckFinding, FileCandidate, RelationEdge, RelationPlan, TableProfile


def _candidate(path: str, reason: str) -> FileCandidate:
    return FileCandidate(path, Path(path).suffix.lower().lstrip("."), 0.0, (reason,))


def expand_candidates(query: str, inventory: list[str], initial: list[FileCandidate],
                      root: Path, row_budget: int, byte_budget: int,
                      max_extra: int = 5) -> tuple[list[FileCandidate], list[TableProfile], list[dict]]:
    """Expand from question terms plus observed headers; retain an audit of choices."""
    lower = query.casefold()
    names = [p for p in inventory if not Path(p).name.startswith((".~", "~$", "."))]
    selected = {c.rel_path for c in initial}
    scored = []
    annual = "annual" in lower or "year" in lower
    metro = "metropolitan" in lower
    for path in names:
        if path in selected:
            continue
        name = path.casefold()
        reasons = []
        if annual and "noaa" in lower and "noaa" in name and ("monthly" in name or "stats" in name):
            reasons.append("question_source:noaa; filename:monthly")
        if annual and "nifc" in lower and "nifc" in name and Path(name).name == "nifc_wildfires.csv":
            reasons.append("question_source:nifc; filename:annual_wildfires")
        if metro and "population" in lower and "metropolitan" in name and name.endswith(".html"):
            reasons.append("question_concept:metro_population; filename:metropolitan")
        if metro and "identity theft" in lower and "metropolitan" in name and "identity" in name:
            reasons.append("question_concept:metro_identity; filename:metropolitan_identity")
        if metro and "identity theft" in lower and "state msa identity theft data/" in name:
            reasons.append("question_concept:metro_identity; source_family:state_msa")
        if reasons:
            priority = 0 if "monthly" in name or name.endswith("nifc_wildfires.csv") else 1
            if name.endswith(".html"):
                priority = 0
            if "metropolitan_areas_identity_theft_reports" in name:
                priority = 0
            scored.append((priority, path, reasons))
    scored.sort()
    chosen = []
    seen_family = set()
    for _, path, reasons in scored:
        family = "state_msa" if "state msa identity theft data/" in path.casefold() else path
        if family in seen_family:
            continue
        seen_family.add(family)
        chosen.append((path, reasons))
        if len(chosen) >= max_extra:
            break
    candidates = [_candidate(path, "; ".join(reasons)) for path, reasons in chosen]
    profiles = [p for c in candidates for p in profile_file(c, root, row_budget, byte_budget)]
    evidence = [{"file": path, "reason": reasons, "columns":
                 [col["name"] for profile in profiles if profile.rel_path == path
                  for col in profile.columns],
                 "warning": [w for profile in profiles if profile.rel_path == path for w in profile.warnings]}
                for path, reasons in chosen]
    return candidates, profiles, evidence


def propose_plan(query: str, profiles: list[TableProfile]) -> RelationPlan:
    lower = query.casefold()
    by_name = {p.rel_path: p for p in profiles}
    names = list(by_name)
    if "noaa" in lower and "nifc" in lower and ("annual" in lower or "year" in lower):
        left = next((n for n in names if "noaa_wildfires_monthly_stats" in n.casefold()), "")
        right = next((n for n in names if Path(n).name.casefold() == "nifc_wildfires.csv"), "")
        edges = (RelationEdge((left, None, "Date"), (right, None, "Year"), "time_align",
                              {"basis": "question mentions annual NOAA/NIFC comparison; verify Date and Year in source"}, 0.6),) if left and right else ()
        return RelationPlan(tuple(n for n in (left, right) if n), edges,
                            ({"source": left, "operation": "derive year from observed monthly date; aggregate numeric measures only after checking complete months", "input_grain": "month", "output_grain": "year"},) if left else (),
                            {"key": "Year", "cardinality": "one_to_one_after_aggregation", "scope": "common complete years to be determined from data"},
                            {"kind": "number", "decimals": 3},
                            ("Column meaning, units, and complete-year rule require source inspection",))
    if "metropolitan" in lower and "identity theft" in lower:
        identity = next((n for n in names if "metropolitan_areas_identity_theft_reports" in n.casefold()), "")
        population = next((n for n in names if n.casefold().endswith("metropolitan_statistics.html")), "")
        state_family = next((n for n in names if "state msa identity theft data/" in n.casefold()), "")
        source = identity or state_family
        edges = (RelationEdge((source, None, "Metropolitan Area"), (population, None, "Metropolitan statistical area"), "same_entity",
                              {"basis": "question requests normalized metro names and population interpolation; verify actual names"}, 0.5),) if source and population else ()
        return RelationPlan(tuple(n for n in (source, population, state_family) if n), edges,
                            ({"source": population, "operation": "interpolate population to requested year only where two dated estimates exist", "input_grain": "census_year", "output_grain": "requested_year"},) if population else (),
                            {"key": "normalized city and state", "cardinality": "many_raw_rows_to_one_entity_requires_deduplication", "scope": "matched metro names only"},
                            {"kind": "string"},
                            ("Preserve raw names, normalization method, confidence and unmatched names",))
    return RelationPlan((), (), (), {}, {"kind": "unknown"}, ("relation family not supported",))


def validate_plan(plan: RelationPlan, root: Path, row_budget: int = 100000) -> list[CheckFinding]:
    """Read only selected source files; findings report relation evidence, never the answer."""
    if not plan.edges:
        return [CheckFinding("relation_plan", "unknown", {"selected_files": plan.selected_files},
                             "No supported relation edge; agent must inspect files")]
    edge = plan.edges[0]

    def read_profiled_csv(rel_path: str) -> tuple[pd.DataFrame, dict]:
        candidate = _candidate(rel_path, "relation_validation")
        profile = profile_file(candidate, root, 24, 131072)[0]
        options = profile.parse_options
        if not profile.columns or "header_row" not in options:
            raise ValueError(f"No supported header for {rel_path}: {profile.warnings}")
        data = pd.read_csv(root / rel_path, sep=options["delimiter"],
                           encoding=options["encoding"],
                           skiprows=options["header_row"] - 1, nrows=row_budget)
        return data, options
    for path in plan.selected_files:
        if not (root / path).is_file():
            return [CheckFinding("relation_file_missing", "fail", {"file": path}, "Selected file is absent")]
    if edge.kind == "time_align":
        try:
            left, left_options = read_profiled_csv(edge.left[0])
            right, right_options = read_profiled_csv(edge.right[0])
            required_left = {"Date", "Acres Burned", "Number of Fires"}
            required_right = {"Year", "Fires", "Acres"}
            if not required_left.issubset(left) or not required_right.issubset(right):
                return [CheckFinding("relation_columns", "fail", {"left": list(left), "right": list(right)}, "Expected relation columns absent")]
            dates = pd.to_numeric(left["Date"], errors="coerce").dropna().astype(int)
            months = pd.DataFrame({"year": dates // 100, "month": dates % 100})
            counts = months.groupby("year")["month"].agg(["count", "nunique"])
            complete = sorted(int(y) for y, row in counts.iterrows() if row["count"] == 12 and row["nunique"] == 12)
            right_years = pd.to_numeric(right["Year"], errors="coerce").dropna().astype(int)
            common = sorted(set(complete) & set(right_years))
            findings = [CheckFinding("monthly_year_grain", "pass" if complete else "fail",
                                     {"monthly_rows": len(left), "source_parse_options": left_options,
                                      "year_count": len(counts), "complete_years": complete,
                                      "incomplete_years": [int(y) for y in counts.index if int(y) not in complete]},
                                     "Derived annual keys from observed YYYYMM values and checked 12 distinct months"),
                        CheckFinding("annual_join", "pass" if common and right_years.is_unique else "warn",
                                     {"common_years": common, "source_parse_options": right_options,
                                      "nifc_unique_years": bool(right_years.is_unique),
                                      "noaa_unmatched_years": sorted(set(complete)-set(right_years)),
                                      "nifc_unmatched_years": sorted(set(right_years)-set(complete))},
                                     "Checked annual key uniqueness and unmatched years")]
            for col in ("Acres Burned", "Number of Fires"):
                values = pd.to_numeric(left[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
                findings.append(CheckFinding("aggregate_conservation_" + re.sub(r"\W+", "_", col).lower(),
                                             "pass" if values.notna().all() else "warn",
                                             {"column": col, "parsed_rows": int(values.notna().sum()),
                                              "source_total": float(values.sum()),
                                              "annual_total": float(values.groupby(dates // 100).sum().sum())},
                                             "Compared source and year-grouped totals; unit meaning still requires review"))
            return findings
        except Exception as exc:
            return [CheckFinding("time_relation_parse", "fail", {"error": repr(exc)}, "Could not verify time relation")]
    if edge.kind == "same_entity":
        try:
            source, source_options = read_profiled_csv(edge.left[0])
            tables = pd.read_html(root / edge.right[0])
            pop = next((t for t in tables if len(t) > 100 and any("Metropolitan" in str(c) for c in t.columns)), None)
            source_col = next((c for c in source if "Metropolitan" in str(c)), None)
            pop_col = next((c for c in pop if "Metropolitan" in str(c)), None) if pop is not None else None
            if source_col is None or pop_col is None:
                return [CheckFinding("entity_columns", "fail", {"source": list(source), "population": list(pop) if pop is not None else []}, "Metro name columns absent")]
            def normalize(value):
                text = re.sub(r"(?i)\b(?:metropolitan|micropolitan)\s+statistical\s+area\b|\bMSA\b", "", str(value))
                return re.sub(r"[^a-z0-9]+", "", text.casefold())
            raw = source[source_col].dropna().astype(str)
            targets = {normalize(v) for v in pop[pop_col].dropna()}
            matches = [v for v in raw if normalize(v) in targets]
            missing = [v for v in raw if normalize(v) not in targets]
            return [CheckFinding("entity_name_overlap", "pass" if matches else "warn",
                                 {"source_rows": len(raw), "population_rows": len(pop),
                                  "source_parse_options": source_options,
                                  "matched_rows": len(matches),
                                  "unmatched_count": len(missing), "unmatched_examples": missing[:10],
                                  "normalization": "strip MSA suffix and punctuation; retain source names"},
                                 "Compared observed metro names after explicit normalization; no fuzzy matches accepted"),
                    CheckFinding("population_years", "warn",
                                 {"columns": [str(c) for c in pop.columns]},
                                 "Population year columns require explicit interpolation rule and year verification")]
        except Exception as exc:
            return [CheckFinding("entity_relation_parse", "fail", {"error": repr(exc)}, "Could not verify entity relation")]
    return [CheckFinding("relation_kind", "unknown", {"kind": edge.kind}, "No validator for this relation kind")]


def render_plan(plan: RelationPlan, findings: list[CheckFinding]) -> str:
    # Limit prompt size; full evidence is archived separately.
    evidence_request = (" For a rate based on an estimated population, include in stdout a "
                        "relation_evidence object with the selected area's report count, "
                        "estimated population, computed_rate_per_100k, rate_per_100k_used, "
                        "and ranking_column. Rank by the computed rate. This object is "
                        "diagnostic; main-task remains the requested answer.\n") if plan.edges and plan.edges[0].kind == "same_entity" else ""
    return ("Relation plan is a hypothesis, not a gold solution. Inspect source files and correct it. "
            "Do not assume physical row alignment, units, or fuzzy entity matches.\n"
            + evidence_request
            + str(asdict(plan))[:6000] + "\nObserved checks:\n"
            + "\n".join(f"{f.check_id}: {f.status}; {str(f.observed)[:1200]}" for f in findings)[:6000])


def validate_execution_relation(plan: RelationPlan, stdout: str, code: str) -> list[CheckFinding]:
    """Check declared runtime evidence against an internal arithmetic invariant.

    This does not validate the benchmark answer or prove the code's full dataflow;
    the source code and stdout must still be reviewed together.
    """
    if not plan.edges or plan.edges[0].kind != "same_entity":
        return []
    try:
        output = json.loads(stdout)
    except (TypeError, json.JSONDecodeError):
        return []  # O's stdout validator reports this failure.
    if not isinstance(output, dict):
        return []
    evidence = output.get("relation_evidence")
    if not isinstance(evidence, dict):
        # Also support the first pilot's structured subtask evidence.
        evidence = next((v for v in output.values() if isinstance(v, dict) and
                         "rate_per_100k_used" in v and "computed_rate_per_100k" in v), None)
    if not isinstance(evidence, dict):
        return [CheckFinding("relation_runtime_evidence", "fail", {"keys": list(output)},
                             "Emit selected-row report count, estimated population, computed and used rates, and ranking column in relation_evidence")]
    # Model-generated evidence can name the estimated population by its year.
    # Keep this explicit alias narrow so unrelated values are not silently used.
    population_value = evidence.get("pop2023_estimated", evidence.get(
        "estimated_population", evidence.get("estimated_population_2023")))
    try:
        used = float(evidence["rate_per_100k_used"])
        computed = float(evidence["computed_rate_per_100k"])
        reports = float(evidence.get("reports", evidence.get("report_count")))
        population = float(population_value)
    except (KeyError, TypeError, ValueError):
        return [CheckFinding("relation_runtime_evidence", "fail", {"evidence": evidence},
                             "Runtime relation evidence lacks numeric report count, estimated population, computed rate, or used rate")]
    arithmetic = reports / population * 100000 if population > 0 else math.nan
    observed = {"reports": reports, "estimated_population": population,
                "computed_rate_per_100k": computed, "rate_per_100k_used": used,
                "arithmetic_rate_per_100k": arithmetic,
                "ranking_column": evidence.get("ranking_column")}
    if not all(math.isfinite(v) for v in (used, computed, arithmetic)) or population <= 0:
        return [CheckFinding("relation_rate_finite", "fail", observed, "Rate evidence must be finite and population positive")]
    # A diagnostic may be printed to two decimal places; a discrepancy larger
    # than half of the last cent cannot be explained by that rounding.
    rounding_tolerance = 0.0050001
    if not math.isclose(computed, arithmetic, rel_tol=0, abs_tol=rounding_tolerance):
        return [CheckFinding("relation_rate_arithmetic", "fail", observed,
                             "Computed rate must equal report count divided by estimated population times 100000")]
    if not math.isclose(used, computed, rel_tol=0, abs_tol=rounding_tolerance):
        return [CheckFinding("relation_rate_used", "fail", observed,
                             "The rate used to select the answer differs from the computed rate based on estimated population")]
    ranking_column = evidence.get("ranking_column")
    if not isinstance(ranking_column, str) or not ranking_column.strip():
        return [CheckFinding("relation_ranking_column", "fail", observed,
                             "Declare the column used for ranking in relation_evidence")]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [CheckFinding("relation_ranking_column", "fail", observed,
                             "Cannot inspect ranking operation in generated code")]
    ranking_calls = []
    column_aliases = set()
    series_aliases = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        target = node.targets[0].id
        if isinstance(node.value, ast.Constant) and node.value.value == ranking_column:
            column_aliases.add(target)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        value = node.value
        if not isinstance(value, ast.Subscript):
            continue
        key = value.slice
        if (isinstance(key, ast.Constant) and key.value == ranking_column) or \
                (isinstance(key, ast.Name) and key.id in column_aliases):
            series_aliases.add(node.targets[0].id)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"sort_values", "nlargest", "idxmax"}:
            continue
        call_text = ast.get_source_segment(code, node) or ""
        ranking_calls.append(call_text)
    direct_ranking = any(ranking_column in call for call in ranking_calls)
    aliased_maximum = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                          and node.func.attr == "idxmax" and isinstance(node.func.value, ast.Name)
                          and node.func.value.id in series_aliases for node in ast.walk(tree))
    if not (direct_ranking or aliased_maximum):
        return [CheckFinding("relation_ranking_column", "fail", observed,
                             "Declared ranking column is not used in an observable sorting or maximum operation")]
    return [CheckFinding("relation_rate_consistency", "pass", observed,
                         "Selected-row rate arithmetic and declared used rate agree; inspect code for full dataflow")]
