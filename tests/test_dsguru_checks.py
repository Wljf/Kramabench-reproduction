"""Focused checks against real KramaBench files and answer contracts."""

from pathlib import Path
import unittest

from systems.dsguru.checks.profiler import profile_file
from systems.dsguru.checks.retrieval import rank_candidates
from systems.dsguru.checks.schemas import FileCandidate
from systems.dsguru.checks.validators import (
    derive_contract, validate_answer, validate_plan_json, validate_stdout,
)

ROOT = Path(__file__).resolve().parents[1] / "data"


class InputProfileChecks(unittest.TestCase):
    def test_office_sidecars_do_not_consume_profile_budget(self):
        names = [".~table.xlsx", "~$table.xlsx", "table.xlsx", "other.csv"]
        selected = rank_candidates("table", names, top_k=2)
        self.assertEqual([item.rel_path for item in selected], ["table.xlsx", "other.csv"])

    def test_excel_nonfirst_header_duplicate_names_and_distinct_age_axes(self):
        profile = profile_file(FileCandidate("climateMeasurements.xlsx", "xlsx"),
                               ROOT / "archeology/input", row_budget=24)[0]
        self.assertEqual(profile.parse_options["header_row"], 6)
        self.assertIn("duplicate_columns:Age_ky", profile.warnings)
        self.assertEqual(len(profile.column_groups), 4)
        self.assertTrue(any(item["status"] == "different" for item in profile.row_alignment))
        self.assertTrue(any(item["status"] == "sample_agrees" for item in profile.row_alignment))

    def test_excel_documentation_sheet_preserved_as_warning(self):
        profile = profile_file(FileCandidate("1-s2.0-S0092867420301070-mmc4.xlsx", "xlsx"),
                               ROOT / "biomedical/input", row_budget=8)[0]
        self.assertEqual(profile.sheet, "README")
        self.assertIn("documentation_sheet", profile.warnings)

    def test_csv_preamble_and_real_header(self):
        cases = (
            ("legal", "csn-data-book-2024-csv/CSVs/2024_CSN_State_Top_Ten_Report_Categories.csv", 3, "State"),
            ("wildfire", "noaa_wildfires_monthly_stats.csv", 4, "Date"),
        )
        for domain, filename, header_row, first_column in cases:
            with self.subTest(domain=domain):
                profile = profile_file(FileCandidate(filename, "csv"),
                                       ROOT / domain / "input", row_budget=15)[0]
                self.assertEqual(profile.parse_options["header_row"], header_row)
                self.assertEqual(profile.columns[0]["name"], first_column)
                self.assertIn("non_first_row_header", profile.warnings)


class OutputContractChecks(unittest.TestCase):
    def test_plan_requires_array_of_objects_and_main_task(self):
        self.assertEqual(validate_plan_json('{"id":"main-task"}')[0].check_id, "plan_shape")
        self.assertEqual(validate_plan_json('["main-task"]')[0].check_id, "plan_items")
        self.assertEqual(validate_plan_json('[{"id":"subtask-1"}]')[0].check_id, "plan_ids")
        self.assertEqual(validate_plan_json('[{"id":"main-task"}]')[0].status, "pass")

    def test_stdout_and_type_errors(self):
        contract = derive_contract("Which region had the most rainfall? Answer with only the region name.")
        self.assertEqual(contract.expected_kind, "string")
        self.assertEqual(validate_stdout('warning\n{"main-task":"Ashburnham"}', contract)[0].status, "fail")
        self.assertEqual(validate_stdout('{"other":"Ashburnham"}', contract)[0].check_id, "stdout_main_task")
        self.assertEqual(validate_stdout('{"main-task":{"region":"Ashburnham"}}', contract)[1].status, "fail")
        self.assertEqual(validate_stdout('{"main-task":"Ashburnham"}', contract)[1].status, "pass")

    def test_list_number_and_unknown_contracts(self):
        self.assertEqual(derive_contract("Answer in a list of numbers.").expected_kind, "list")
        number = derive_contract("What is the correlation coefficient? Round to three decimal places.")
        self.assertEqual((number.expected_kind, number.decimals), ("number", 3))
        self.assertEqual(validate_answer(float("nan"), number)[1].check_id, "answer_finite")
        self.assertEqual(validate_answer(0.5194, number)[1].check_id, "answer_decimals")
        self.assertEqual(derive_contract("Discuss the records.").expected_kind, "unknown")

    def test_plural_question_shapes_are_not_forced_to_strings(self):
        self.assertEqual(derive_contract('Which states had "Identity Theft" as their top category?').expected_kind, "list")
        self.assertEqual(derive_contract("Between 2002 and 2023, which years had a higher rate?").expected_kind, "list")
        self.assertEqual(derive_contract("What are the histological grades of tumors found?").expected_kind, "list")
        self.assertEqual(derive_contract("Report in a pair of numbers.").expected_kind, "list")
        self.assertEqual(derive_contract("What is the average Potassium in ppm?").expected_kind, "number")


if __name__ == "__main__":
    unittest.main()
