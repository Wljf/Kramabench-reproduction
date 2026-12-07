"""Offline integration check for the experimental IO system."""

import json
import tempfile
import unittest
from pathlib import Path

from systems.dsguru.checked_system import CheckedFewShotSystem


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


class CheckedFlowTests(unittest.TestCase):
    def test_bad_plan_then_repair_within_budget_and_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            (data / "records.csv").write_text("description\nYear,Count\n2020,3\n", encoding="utf-8")
            system = CheckedFewShotSystem.__new__(CheckedFewShotSystem)
            system.name = "CheckedTest"
            system.output_dir = str(root / "scratch")
            system.dataset_directory = str(data)
            system.dataset = {"records.csv": "description\nYear,Count\n2020,3\n"}
            system.supply_data_snippet = True
            system.number_sampled_rows = 10
            system.max_tries = 5
            system.verbose = False
            system.debug = False
            system.llm = ScriptedLLM([
                '```json\n{"id":"main-task"}\n```\n```python\nprint(3)\n```',
                '```json\n[{"id":"main-task","subtasks":[]}]\n```\n'
                '```python\nimport json\nprint(json.dumps({"main-task": 3}))\n```',
            ])
            result = system.run_few_shot("How many records?", "test-1")
            self.assertEqual(system.llm.calls, 2)
            self.assertEqual(result["explanation"]["answer"], 3)
            self.assertEqual(result["token_usage"], 20)
            archive = root / "scratch" / "test-1" / "_intermediate"
            self.assertTrue((archive / "profiles.json").exists())
            self.assertTrue((archive / "response-0.txt").exists())
            findings = [json.loads(line) for line in (archive / "check_findings.jsonl").read_text().splitlines()]
            self.assertTrue(any(item["check_id"] == "plan_shape" and item["status"] == "fail"
                                for item in findings))
            self.assertTrue(any(item["check_id"] == "stdout_json" and item["status"] == "pass"
                                for item in findings))


if __name__ == "__main__":
    unittest.main()
