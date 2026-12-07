#!/usr/bin/env python3
"""Run one parent task plus independent gold subtasks in an isolated archive."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = [
    "BaselineLLMSystemDeepSeekFlashOneShot",
    "BaselineLLMSystemDeepSeekFlashFewShot",
    "SmolagentsDeepResearchDeepSeekFlash",
    "SmolagentsReflexionDeepSeekFlash",
    "SmolagentsPDTDeepSeekFlash",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="archeology-easy-6")
    p.add_argument("--sut", choices=SYSTEMS, default=SYSTEMS[0])
    p.add_argument("--batch", required=True)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        p.error("Use .venv-repro/bin/python")
    domain = args.task.split("-")[0]
    source = ROOT / "workload" / f"{domain}.json"
    selected = [t for t in json.loads(source.read_text()) if t["id"] == args.task]
    if len(selected) != 1 or not selected[0].get("subtasks"):
        p.error("Task must exist and have independent subtasks")
    run = ROOT / "experiment_runs" / args.batch / args.task / args.sut
    run.mkdir(parents=True, exist_ok=False)
    name = f"{args.batch}-{args.task}"
    temp = ROOT / "workload" / f"{name}.json"
    if temp.exists():
        p.error(f"Temporary workload exists: {temp}")
    temp.write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    shutil.copy2(temp, run / "workload.json")
    scratch_root = ROOT / "system_scratch" / args.sut
    task_ids = [selected[0]["id"], *(t["id"] for t in selected[0]["subtasks"])]
    for task_id in task_ids:
        scratch = scratch_root / task_id
        if scratch.exists():
            shutil.copytree(scratch, run / "preexisting_scratch" / task_id)
            shutil.rmtree(scratch)
    command = [sys.executable, "-u", "evaluate.py", "--sut", args.sut,
               "--workload", name, "--dataset", domain,
               "--result_directory", str(run / "results"), "--num_workers", "1",
               "--run_subtasks", "--use_truth_subset", "--no_pipeline_eval"]
    manifest = {"task_id": args.task, "system": args.sut, "command": command,
                "expected_subtasks": len(selected[0]["subtasks"]),
                "started_at": datetime.now().isoformat(), "status": "running"}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    try:
        with (run / "run.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=args.timeout)
        manifest["exit_code"] = result.returncode
    except subprocess.TimeoutExpired:
        manifest["status"] = "timeout"
    except Exception as exc:
        manifest["status"] = "exception"
        manifest["exception"] = repr(exc)
    finally:
        # Subtask scratch trees are siblings of the parent task tree.
        for task_id in task_ids:
            path = scratch_root / task_id
            if path.exists():
                shutil.copytree(path, run / "scratch" / task_id)
        temp.unlink(missing_ok=True)
        measures = list((run / "results" / args.sut).glob("*measures*.csv"))
        ids = set()
        for path in measures:
            with path.open(newline="") as f:
                ids.update(row["task_id"] for row in csv.DictReader(f))
        expected = {selected[0]["id"], *(t["id"] for t in selected[0]["subtasks"])}
        manifest["measures_files"] = [str(path.relative_to(run)) for path in measures]
        manifest["scored_task_ids"] = sorted(ids)
        if manifest["status"] == "running":
            manifest["status"] = "evaluated" if manifest.get("exit_code") == 0 and expected <= ids else "incomplete"
        manifest["finished_at"] = datetime.now().isoformat()
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{manifest['status']}: {run}")
    print(f"Scored {len(ids)}/{len(expected)} expected parent/subtask IDs")


if __name__ == "__main__":
    main()
