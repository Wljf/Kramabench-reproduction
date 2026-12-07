#!/usr/bin/env python3
"""Run two non-statistical IOR Full pilots and archive every generated artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "BaselineLLMSystemDeepSeekFlashFewShotIOR"
TASKS = (("wildfire", "wildfire-hard-6"), ("legal", "legal-hard-2"))
SOURCES = ("evaluate.py", "benchmark/benchmark.py", "benchmark/evaluator.py",
           "benchmark/metrics.py", "systems/dsguru/baseline_system.py",
           "systems/dsguru/baseline_system_variations.py", "systems/dsguru/checked_system.py",
           "systems/dsguru/checks/schemas.py", "systems/dsguru/checks/profiler.py",
           "systems/dsguru/checks/retrieval.py", "systems/dsguru/checks/validators.py",
           "systems/dsguru/checks/relation_planner.py", "scripts/run_relation_pilot.py")


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.batch):
        parser.error("Invalid batch name")
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        parser.error("Run with .venv-repro/bin/python")
    if not (ROOT / ".env").exists() and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("DeepSeek credentials unavailable")
    batch = ROOT / "experiment_runs" / args.batch
    if batch.exists():
        parser.error("Batch exists; use a fresh name")
    batch.mkdir(parents=True)
    write(batch / "batch_manifest.json", {
        "kind": "IOR_end_to_end_pilot", "counts_as_effect_experiment": False,
        "system": SYSTEM, "tasks": TASKS, "created_at": datetime.now().isoformat(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCES},
        "workload_sha256": {domain: hashlib.sha256((ROOT / "workload" / f"{domain}.json").read_bytes()).hexdigest()
                            for domain, _ in TASKS},
    })
    for name in SOURCES:
        destination = batch / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    for domain, task_id in TASKS:
        run = batch / task_id
        run.mkdir()
        source = next(item for item in json.loads((ROOT / "workload" / f"{domain}.json").read_text())
                      if item["id"] == task_id)
        workload_name = f"{args.batch}_{task_id}"
        temp = ROOT / "workload" / f"{workload_name}.json"
        temp.write_text(json.dumps([source], ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(temp, run / "workload.json")
        scratch = ROOT / "system_scratch" / SYSTEM / task_id
        if scratch.exists():
            shutil.copytree(scratch, run / "preexisting_scratch")
            shutil.rmtree(scratch)
        command = [sys.executable, "-u", "evaluate.py", "--sut", SYSTEM,
                   "--workload", workload_name, "--dataset", domain,
                   "--result_directory", str(run / "results"),
                   "--num_workers", "1", "--no_pipeline_eval"]
        print(f"RUN {task_id} {SYSTEM}", flush=True)
        status = {"task_id": task_id, "command": command, "started_at": datetime.now().isoformat(),
                  "counts_as_effect_experiment": False}
        try:
            with (run / "run.log").open("w", encoding="utf-8") as stream:
                completed = subprocess.run(command, cwd=ROOT, stdout=stream,
                                           stderr=subprocess.STDOUT, timeout=args.timeout)
            status["exit_code"] = completed.returncode
            status["status"] = "finished" if completed.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status["status"] = "timeout"
        except KeyboardInterrupt:
            status["status"] = "interrupted"
        finally:
            if scratch.exists():
                shutil.copytree(scratch, run / "scratch")
                shutil.rmtree(scratch)
            temp.unlink(missing_ok=True)
            intermediate = run / "scratch" / "_intermediate"
            required = ("inventory.json", "candidates.json", "profiles.json",
                        "candidate_expansion.json", "relation_plan.json", "relation_findings.json",
                        "check_findings.jsonl")
            status["artifacts_present"] = {name: (intermediate / name).exists() for name in required}
            status["finished_at"] = datetime.now().isoformat()
            write(run / "manifest.json", status)
        print(f"{task_id}: {status['status']}; artifacts={sum(status['artifacts_present'].values())}/{len(required)}", flush=True)
        if status["status"] == "interrupted":
            print("Pilot interrupted; remaining task not started", flush=True)
            return
    print(f"Archived pilots at {batch}")


if __name__ == "__main__":
    main()
