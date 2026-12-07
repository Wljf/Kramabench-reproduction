#!/usr/bin/env python3
"""Run the six reviewed gold_wrong tasks against six local agent variants.

Each task/system pair is run once, sequentially, and archived before the next run.
The original workload gold is left intact. No cache is reused.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "archeology": ["archeology-hard-1", "archeology-hard-2", "archeology-easy-4"],
    "biomedical": ["biomedical-hard-5"],
    "legal": ["legal-hard-1", "legal-hard-24"],
}
SYSTEMS = [
    "BaselineLLMSystemDeepSeekFlashNaive",
    "BaselineLLMSystemDeepSeekFlashOneShot",
    "BaselineLLMSystemDeepSeekFlashFewShot",
    "SmolagentsDeepResearchDeepSeekFlash",
    "SmolagentsReflexionDeepSeekFlash",
    "SmolagentsPDTDeepSeekFlash",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default=datetime.now().strftime("gold_wrong_%Y%m%d_%H%M%S"))
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--tasks", nargs="+", default=sum(TASKS.values(), []))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="Maximum seconds per task/system run")
    args = parser.parse_args()
    known = set(sum(TASKS.values(), []))
    if not set(args.tasks) <= known:
        parser.error(f"Unknown tasks: {sorted(set(args.tasks) - known)}")
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        parser.error("Run with .venv-repro/bin/python")
    if not (ROOT / ".env").exists() and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("DeepSeek credentials are unavailable")

    batch = ROOT / "experiment_runs" / args.batch
    batch.mkdir(parents=True, exist_ok=args.resume)
    (batch / "python_version.txt").write_text(sys.version)
    with (batch / "pip_freeze.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    rows = []
    for domain, task_ids in TASKS.items():
        source = ROOT / "workload" / f"{domain}.json"
        source_tasks = {t["id"]: t for t in json.loads(source.read_text())}
        for task_id in task_ids:
            if task_id not in args.tasks:
                continue
            for system in args.systems:
                run = batch / task_id / system
                if (run / "manifest.json").exists() and args.resume:
                    print(f"SKIP {task_id} {system}", flush=True)
                    continue
                run.mkdir(parents=True, exist_ok=False)
                workload_name = f"{args.batch}-{task_id}"
                workload_file = ROOT / "workload" / f"{workload_name}.json"
                workload_file.write_text(json.dumps([source_tasks[task_id]], ensure_ascii=False, indent=2))
                shutil.copy2(workload_file, run / "workload.json")
                cmd = [sys.executable, "-u", "evaluate.py", "--sut", system,
                       "--workload", workload_name, "--dataset", domain,
                       "--result_directory", str(run / "results"),
                       "--num_workers", "1"]
                scratch = ROOT / "system_scratch" / system / task_id
                if scratch.exists():
                    shutil.copytree(scratch, run / "preexisting_scratch")
                    shutil.rmtree(scratch)
                manifest = {"task_id": task_id, "system": system, "domain": domain,
                            "command": cmd, "source_workload_sha256": digest(source),
                            "started_at": datetime.now().isoformat(), "status": "running"}
                (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
                print(f"RUN {task_id} {system}", flush=True)
                try:
                    with (run / "run.log").open("w") as log:
                        proc = subprocess.run(cmd, cwd=ROOT, stdout=log,
                                              stderr=subprocess.STDOUT, check=False,
                                              timeout=args.timeout)
                    manifest["exit_code"] = proc.returncode
                    if scratch.exists():
                        shutil.copytree(scratch, run / "scratch")
                    measures = list((run / "results" / system).glob("*measures*.csv"))
                    metrics = {}
                    for path in measures:
                        with path.open(newline="") as f:
                            for row in csv.DictReader(f):
                                if row.get("task_id") == task_id:
                                    metrics[row["metric"]] = row["value"]
                    manifest["metrics"] = metrics
                    manifest["status"] = "complete" if proc.returncode == 0 and measures else "failed"
                except Exception as exc:
                    manifest["status"] = "exception"
                    manifest["exception"] = repr(exc)
                finally:
                    manifest["finished_at"] = datetime.now().isoformat()
                    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
                    workload_file.unlink(missing_ok=True)
                rows.append({"task_id": task_id, "system": system,
                             "status": manifest["status"], "exit_code": manifest.get("exit_code"),
                             "success": manifest.get("metrics", {}).get("success"),
                             "llm_code_eval": manifest.get("metrics", {}).get("llm_code_eval"),
                             "run_path": str(run)})
                with (batch / "summary.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    print(f"Batch archived at {batch}")


if __name__ == "__main__":
    main()
