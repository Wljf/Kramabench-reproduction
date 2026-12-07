"""Check the preregistered comparison plan without invoking the model."""

import unittest

from scripts.run_dsguru_io_ablation import MAIN_TASKS, PILOT_IDS, plan_jobs, read_tasks


class IOAblationPlanTests(unittest.TestCase):
    def test_fixed_tasks_exist_and_main_has_interleaved_pairs(self):
        read_tasks(MAIN_TASKS)
        self.assertEqual(len(MAIN_TASKS), 8)
        self.assertFalse({"archeology-hard-1", "archeology-hard-2", "archeology-easy-4"}
                         & {task_id for _, task_id, _ in MAIN_TASKS})
        jobs = plan_jobs(MAIN_TASKS, 3)
        self.assertEqual(len(jobs), 48)
        first = [item[4] for item in jobs if item[2] == "environment-easy-5"]
        self.assertEqual(first, ["B", "IO", "IO", "B", "B", "IO"])
        pilot = [item for item in MAIN_TASKS if item[1] in PILOT_IDS]
        self.assertEqual(len(plan_jobs(pilot, 1)), 4)


if __name__ == "__main__":
    unittest.main()
