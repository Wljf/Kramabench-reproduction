"""Experimental DS-Guru FewShot with input profiling and delivery checks.

The original baseline class is deliberately untouched. This variant never reads
workload gold, reference files, answer types, or prior answers.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .baseline_system import BaselineLLMSystem
from .baseline_utils import extract_code
from .checks.profiler import profile_file
from .checks.retrieval import rank_candidates
from .checks.schemas import CheckFinding
from .checks.validators import derive_contract, validate_plan_json, validate_stdout
from .checks.relation_planner import (expand_candidates, propose_plan, validate_plan,
                                      render_plan, validate_execution_relation)
from .checks.schemas import FileCandidate, TableProfile


class CheckedFewShotSystem(BaselineLLMSystem):
    """IO experiment arm: compact file profiles and bounded answer repair."""

    top_k = 5
    row_budget = 24
    byte_budget = 131072

    def _write_json(self, name: str, value: object) -> None:
        path = Path(self.question_intermediate_dir) / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get_input_data(self, filenames) -> str:
        inventory = list(dict.fromkeys(filenames))
        candidates = rank_candidates("" if not hasattr(self, "_checked_query") else self._checked_query,
                                     inventory, self.top_k)
        profiles = []
        for candidate in candidates:
            profiles.extend(profile_file(candidate, Path(self.dataset_directory),
                                         self.row_budget, self.byte_budget))
        self._write_json("inventory.json", inventory)
        self._write_json("candidates.json", [asdict(item) for item in candidates])
        self._write_json("profiles.json", [asdict(item) for item in profiles])
        selected = {item.rel_path for item in candidates}
        self._write_json("retrieval.json", {
            "selected": [item.rel_path for item in candidates],
            "not_profiled": [name for name in inventory if name not in selected],
            "reason": "filename-token ranking; Office sidecars excluded from profile budget; all files remain accessible",
        })
        lines = ["The full file inventory and paths below remain available. The following are bounded structural observations, not verified schemas. Inspect original files before relying on a header, unit, or row alignment."]
        for item in profiles:
            compact = {
                "file": item.rel_path, "sheet": item.sheet,
                "parse_options": item.parse_options,
                "header_candidates": item.header_candidates,
                "columns": [{"index": col["index"], "name": col["name"],
                             "inferred_type": col["inferred_type"]} for col in item.columns],
                "column_groups": item.column_groups,
                "row_alignment": item.row_alignment,
                "warnings": item.warnings,
                "raw_preview": item.raw_preview[:3] if item.warnings else (),
            }
            lines.append(json.dumps(compact, ensure_ascii=False, default=str))
        return "\n".join(lines)

    def generate_prompt(self, query: str, subset_files=None) -> str:
        self._checked_query = query
        # Full remains Full: the complete inventory is rendered by the base prompt.
        return super().generate_prompt(query, subset_files or [])

    def execute_code(self, code_fp, try_number: int):
        """Record exit status so ordinary stderr warnings are distinguishable."""
        try:
            result = subprocess.run([sys.executable, code_fp], capture_output=True,
                                    text=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            result = subprocess.CompletedProcess(
                [sys.executable, code_fp], 124,
                stdout=exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                stderr="Execution timed out after 300 seconds",
            )
        base = Path(self.question_intermediate_dir) / f"pipeline-{try_number}"
        output_fp, error_fp = str(base) + "_out.json", str(base) + "_errors.txt"
        Path(output_fp).write_text(result.stdout, encoding="utf-8")
        Path(error_fp).write_text(result.stderr, encoding="utf-8")
        (base.parent / f"exit_code-{try_number}.txt").write_text(str(result.returncode), encoding="utf-8")
        return output_fp, error_fp

    def _record_findings(self, attempt: int, findings: list[CheckFinding]) -> None:
        path = Path(self.question_intermediate_dir) / "check_findings.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            for item in findings:
                stream.write(json.dumps({"attempt": attempt, **asdict(item)},
                                        ensure_ascii=False, default=str) + "\n")

    def _validate_execution_relation(self, stdout: str, code: str) -> list[CheckFinding]:
        return []

    @staticmethod
    def _feedback(findings: list[CheckFinding], code: str = "") -> str:
        errors = [item for item in findings if item.status == "fail"]
        details = "\n".join(f"- {item.check_id}: {item.message}; observed={item.observed}"
                            for item in errors)[:4000]
        return ("Revise the prior solution using these observed delivery or execution errors. "
                "Return a complete JSON plan in a ```json block and complete Python code in a ```python block. "
                "Keep the answer supported by the data; do not guess a value.\n"
                f"{details}\nPrevious code:\n{code[:12000]}")

    def run_few_shot(self, query: str, query_id: str, subset_files=None) -> dict:
        self._init_output_dir(query_id)
        # Never inherit a stale plan or findings from a previous run of this ID.
        intermediate = Path(self.question_intermediate_dir)
        (intermediate / "check_findings.jsonl").write_text("", encoding="utf-8")
        plan_path = Path(self.question_output_dir) / "answer.json"
        if plan_path.exists():
            plan_path.unlink()
        prompt = self.generate_prompt(query, subset_files or [])
        contract = derive_contract(query)
        self._write_json("output_contract.json", asdict(contract))
        messages = [{"role": "system", "content": "You are an experienced data scientist."}]
        tokens = {"token_usage": 0, "token_usage_input": 0, "token_usage_output": 0}
        last_code = ""
        last_findings: list[CheckFinding] = []
        for attempt in range(self.max_tries):
            messages.append({"role": "user", "content": prompt})
            response = self.llm(messages)
            messages.append({"role": "assistant", "content": response})
            (intermediate / f"response-{attempt}.txt").write_text(response, encoding="utf-8")
            for field, attr in (("token_usage", "total_tokens"),
                                ("token_usage_input", "input_tokens"),
                                ("token_usage_output", "output_tokens")):
                tokens[field] += getattr(self.llm, attr, 0)
            self._write_json(f"token_count-{attempt}.json", {
                field: getattr(self.llm, attr, 0) for field, attr in
                (("token_usage", "total_tokens"), ("token_usage_input", "input_tokens"),
                 ("token_usage_output", "output_tokens"))})
            plan_text = extract_code(response, pattern=r"```json(.*?)```")
            if plan_text:
                plan_path.write_text(plan_text, encoding="utf-8")
            code = extract_code(response, pattern=r"```python(.*?)```")
            last_code = code or last_code
            code_path = intermediate / f"pipeline-{attempt}.py"
            code_path.write_text(code, encoding="utf-8")
            current_plan = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
            findings = validate_plan_json(current_plan)
            if not code:
                findings.append(CheckFinding("code_missing", "fail", {}, "Python code block is missing"))
            if not any(item.status == "fail" for item in findings):
                out_path, err_path = self.execute_code(str(code_path), attempt)
                exit_code = int((intermediate / f"exit_code-{attempt}.txt").read_text())
                if exit_code != 0:
                    findings.append(CheckFinding("execution", "fail",
                                                 {"exit_code": exit_code,
                                                  "stderr_tail": Path(err_path).read_text(errors="replace")[-1200:]},
                                                 "Generated code did not complete successfully"))
                else:
                    stderr = Path(err_path).read_text(errors="replace")
                    if stderr:
                        findings.append(CheckFinding("stderr_warning", "warn",
                                                     {"stderr_tail": stderr[-1200:]},
                                                     "Code completed with stderr output"))
                    stdout = Path(out_path).read_text(encoding="utf-8")
                    findings.extend(validate_stdout(stdout, contract))
                    if not any(item.status == "fail" for item in findings):
                        findings.extend(self._validate_execution_relation(stdout, code))
                if not any(item.status == "fail" for item in findings):
                    # process_response treats any nonempty stderr as failure; warnings
                    # have already been archived and checked with the real exit status.
                    answer = self.process_response(str(plan_path), out_path, error_fp=None)
                    self._record_findings(attempt, findings)
                    return {"explanation": answer, "pipeline_code": code, **tokens}
            self._record_findings(attempt, findings)
            last_findings = findings
            prompt = self._feedback(findings, code)
        reason = ", ".join(item.check_id for item in last_findings if item.status == "fail")
        return {"explanation": {"id": "main-task",
                                "answer": f"Pipeline not successful after {self.max_tries} tries: {reason}"},
                "pipeline_code": last_code, **tokens}


class CheckedRelationFewShotSystem(CheckedFewShotSystem):
    """IOR arm: expand candidate evidence and validate a relation hypothesis."""

    expansion_budget = 5

    def _validate_execution_relation(self, stdout: str, code: str) -> list[CheckFinding]:
        plan_path = Path(self.question_intermediate_dir) / "relation_plan.json"
        if not plan_path.exists():
            return [CheckFinding("relation_plan_missing", "fail", {}, "Relation plan archive is missing")]
        from .checks.schemas import RelationPlan, RelationEdge
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
        edges = tuple(RelationEdge(**item) for item in raw["edges"])
        plan = RelationPlan(tuple(raw["selected_files"]), edges,
                            tuple(raw["transforms"]), raw["join"], raw["output_contract"],
                            tuple(raw["assumptions"]))
        return validate_execution_relation(plan, stdout, code)

    def get_input_data(self, filenames) -> str:
        input_context = super().get_input_data(filenames)
        intermediate = Path(self.question_intermediate_dir)
        initial = [FileCandidate(**item) for item in json.loads((intermediate / "candidates.json").read_text())]
        root = Path(self.dataset_directory)
        extra, extra_profiles, expansion = expand_candidates(
            self._checked_query, list(filenames), initial, root,
            self.row_budget, self.byte_budget, self.expansion_budget)
        all_profiles = [TableProfile(**item) for item in json.loads((intermediate / "profiles.json").read_text())]
        all_profiles.extend(extra_profiles)
        plan = propose_plan(self._checked_query, all_profiles)
        findings = validate_plan(plan, root)
        self._write_json("candidate_expansion.json", {
            "initial": [item.rel_path for item in initial],
            "added": expansion, "budget": self.expansion_budget,
            "remaining_unprofiled": [name for name in filenames if name not in
                                   {c.rel_path for c in initial + extra}],
        })
        self._write_json("candidates.json", [asdict(item) for item in initial + extra])
        self._write_json("profiles.json", [asdict(item) for item in all_profiles])
        self._write_json("relation_plan.json", asdict(plan))
        self._write_json("relation_findings.json", [asdict(item) for item in findings])
        extra_context = ["Additional source profiles selected from question and file evidence:"]
        for profile in extra_profiles:
            extra_context.append(json.dumps({
                "file": profile.rel_path, "sheet": profile.sheet,
                "parse_options": profile.parse_options,
                "columns": [{"name": c["name"], "inferred_type": c["inferred_type"]}
                            for c in profile.columns],
                "header_candidates": profile.header_candidates,
                "warnings": profile.warnings,
                "raw_preview": profile.raw_preview[:3] if profile.warnings else (),
            }, ensure_ascii=False, default=str)[:3000])
        extra_context.append(render_plan(plan, findings))
        return input_context + "\n" + "\n".join(extra_context)
