"""Regression checks for relation execution evidence from the archived legal pilot."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from systems.dsguru.checks.relation_planner import validate_execution_relation
from systems.dsguru.checks.schemas import RelationEdge, RelationPlan
from systems.dsguru.checked_system import CheckedRelationFewShotSystem


def test_archived_legal_trace_exposes_wrong_ranking_rate():
    root = Path(__file__).resolve().parents[1]
    run = root / "experiment_runs/relation_pilot_retry_20261205/legal-hard-2/scratch/_intermediate"
    raw = json.loads((run / "relation_plan.json").read_text())
    plan = RelationPlan(tuple(raw["selected_files"]),
                        tuple(RelationEdge(**edge) for edge in raw["edges"]),
                        tuple(raw["transforms"]), raw["join"], raw["output_contract"],
                        tuple(raw["assumptions"]))
    findings = validate_execution_relation(
        plan, (run / "pipeline-0_out.json").read_text(),
        (run / "pipeline-0.py").read_text())
    assert any(f.check_id == "relation_rate_used" and f.status == "fail" for f in findings)


def test_runtime_evidence_passes_only_when_used_rate_matches_computation():
    plan = RelationPlan(("a.csv", "b.html"),
                        (RelationEdge(("a.csv", None, "area"), ("b.html", None, "area"),
                                      "same_entity", {}, 0.5),), (), {}, {}, ())
    stdout = json.dumps({"main-task": "A", "relation_evidence": {
        "reports": 50, "estimated_population": 100000,
        "computed_rate_per_100k": 50, "rate_per_100k_used": 50,
        "ranking_column": "computed_rate_per_100k"}})
    findings = validate_execution_relation(plan, stdout,
                                           "df.sort_values('computed_rate_per_100k')")
    assert any(f.check_id == "relation_rate_consistency" and f.status == "pass" for f in findings)


def test_archived_retry_accepts_aliased_maximum_but_rejects_old_sort():
    root = Path(__file__).resolve().parents[1]
    run = root / "experiment_runs/relation_runtime_pilot_retry_20261205/legal-hard-2/scratch/_intermediate"
    raw = json.loads((run / "relation_plan.json").read_text())
    plan = RelationPlan(tuple(raw["selected_files"]),
                        tuple(RelationEdge(**edge) for edge in raw["edges"]),
                        tuple(raw["transforms"]), raw["join"], raw["output_contract"],
                        tuple(raw["assumptions"]))
    for index, expected in ((2, "relation_ranking_column"), (4, "relation_rate_consistency")):
        findings = validate_execution_relation(
            plan, (run / f"pipeline-{index}_out.json").read_text(),
            (run / f"pipeline-{index}.py").read_text())
        assert findings[0].check_id == expected


def test_verified_pilot_accepts_year_named_population_evidence():
    root = Path(__file__).resolve().parents[1]
    run = root / "experiment_runs/relation_runtime_pilot_verified_20261205/legal-hard-2/scratch/_intermediate"
    raw = json.loads((run / "relation_plan.json").read_text())
    plan = RelationPlan(tuple(raw["selected_files"]),
                        tuple(RelationEdge(**edge) for edge in raw["edges"]),
                        tuple(raw["transforms"]), raw["join"], raw["output_contract"],
                        tuple(raw["assumptions"]))
    findings = validate_execution_relation(
        plan, (run / "pipeline-3_out.json").read_text(),
        (run / "pipeline-3.py").read_text())
    assert [(f.check_id, f.status) for f in findings] == [("relation_rate_consistency", "pass")]


def test_ior_run_retries_on_relation_mismatch_and_archives_feedback():
    class ScriptedLLM:
        def __init__(self, responses):
            self.responses = iter(responses)
            self.calls = 0

        def __call__(self, messages):
            self.calls += 1
            self.total_tokens = 10
            self.input_tokens = 7
            self.output_tokens = 3
            return next(self.responses)

    class ReplaySystem(CheckedRelationFewShotSystem):
        def generate_prompt(self, query, subset_files=None):
            plan = RelationPlan(("reports.csv", "population.html"),
                                (RelationEdge(("reports.csv", None, "area"),
                                              ("population.html", None, "area"),
                                              "same_entity", {}, 0.5),), (), {}, {}, ())
            self._write_json("relation_plan.json", {
                "selected_files": list(plan.selected_files),
                "edges": [{"left": list(plan.edges[0].left), "right": list(plan.edges[0].right),
                           "kind": "same_entity", "evidence": {}, "confidence": 0.5}],
                "transforms": [], "join": {}, "output_contract": {}, "assumptions": []})
            return query

    def response(used):
        evidence = {"reports": 50, "estimated_population": 100000,
                    "computed_rate_per_100k": 50, "rate_per_100k_used": used,
                    "ranking_column": "computed_rate_per_100k"}
        code = ("import json\nimport pandas as pd\n"
                "df = pd.DataFrame({'computed_rate_per_100k': [50]})\n"
                "df = df.sort_values('computed_rate_per_100k', ascending=False)\n"
                "print(json.dumps(" + repr({
            "main-task": "Area A", "relation_evidence": evidence}) + "))"
                )
        return ('```json\n[{"id":"main-task"}]\n```\n```python\n' + code + '\n```')

    with tempfile.TemporaryDirectory() as temp:
        system = ReplaySystem.__new__(ReplaySystem)
        system.name = "ReplaySystem"
        system.output_dir = str(Path(temp) / "scratch")
        system.max_tries = 5
        system.verbose = False
        system.llm = ScriptedLLM([response(55), response(50)])
        result = system.run_few_shot("Which metropolitan area has the highest rate?", "case")
        assert system.llm.calls == 2
        assert result["explanation"]["answer"] == "Area A"
        archive = Path(temp) / "scratch/case/_intermediate"
        findings = [json.loads(line) for line in (archive / "check_findings.jsonl").read_text().splitlines()]
        assert any(f["attempt"] == 0 and f["check_id"] == "relation_rate_used" and f["status"] == "fail"
                   for f in findings)
        assert any(f["attempt"] == 1 and f["check_id"] == "relation_rate_consistency" and f["status"] == "pass"
                   for f in findings)
