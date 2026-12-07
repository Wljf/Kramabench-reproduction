#!/usr/bin/env python3
"""Archive the case-study Full runs: DS-Guru 39x3 and smolagents 9x3.

Use --plan pilot for one task in each previously untested domain, then --plan full.
Every task/system run has an isolated result directory and an archived scratch tree.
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
DS = ["BaselineLLMSystemDeepSeekFlashNaive", "BaselineLLMSystemDeepSeekFlashOneShot", "BaselineLLMSystemDeepSeekFlashFewShot"]
SMOL = ["SmolagentsDeepResearchDeepSeekFlash", "SmolagentsReflexionDeepSeekFlash", "SmolagentsPDTDeepSeekFlash"]
DS_TASKS = {
    "archeology": ["archeology-hard-1", "archeology-easy-6", "archeology-easy-8"],
    "astronomy": ["astronomy-easy-1", "astronomy-easy-4", "astronomy-easy-6", "astronomy-hard-7", "astronomy-hard-8", "astronomy-hard-10"],
    "biomedical": ["biomedical-hard-1", "biomedical-easy-2", "biomedical-hard-4", "biomedical-easy-6"],
    "environment": ["environment-easy-1", "environment-easy-2", "environment-easy-5", "environment-hard-7", "environment-hard-9", "environment-hard-12", "environment-hard-14"],
    "legal": ["legal-hard-1", "legal-hard-2", "legal-easy-3", "legal-easy-4", "legal-hard-7", "legal-easy-11", "legal-hard-14", "legal-easy-25", "legal-easy-26"],
    "wildfire": ["wildfire-easy-1", "wildfire-easy-3", "wildfire-hard-4", "wildfire-hard-6", "wildfire-hard-7", "wildfire-easy-8", "wildfire-easy-9", "wildfire-hard-10", "wildfire-easy-13", "wildfire-hard-21"],
}
SMOL_TASKS = ["archeology-easy-6", "astronomy-easy-6", "biomedical-easy-2", "biomedical-hard-4", "environment-easy-2", "legal-hard-2", "legal-easy-26", "wildfire-hard-6", "wildfire-easy-3"]
PILOT = ["astronomy-easy-6", "environment-easy-2", "wildfire-hard-6"]
SNAPSHOT = ["evaluate.py", "deepseek_config.py", "benchmark/benchmark.py", "benchmark/evaluator.py", "benchmark/metrics.py", "benchmark/llm_tools/gpt_interface.py", "systems/dsguru/baseline_system.py", "systems/dsguru/baseline_system_variations.py", "systems/smolagents/smolagents_system_variations.py", "systems/smolagents/pdt.py", "systems/smolagents/reflexion.py", "systems/smolagents/deepresearch.py", "systems/smolagents/smolagents_prompts.py", "systems/smolagents/smolagents_lib/local_python_executor.py", "scripts/run_case_study_repro.py"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", choices=["pilot", "full"], required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--systems", nargs="+", choices=DS + SMOL, default=DS + SMOL)
    parser.add_argument("--reuse-batch", nargs="+", help="Import matching completed Full runs from pilot batches")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        parser.error("Use .venv-repro/bin/python")
    if not args.dry_run and not ((ROOT / ".env").exists() or os.getenv("DEEPSEEK_API_KEY")):
        parser.error("DeepSeek credentials unavailable")
    source = {domain: {t["id"]: t for t in json.loads((ROOT / "workload" / f"{domain}.json").read_text())} for domain in DS_TASKS}
    assert sum(map(len, DS_TASKS.values())) == 39
    assert len(SMOL_TASKS) == 9
    jobs = []
    for domain, ids in DS_TASKS.items():
        for task_id in ids:
            assert task_id in source[domain], task_id
            if args.plan == "pilot" and task_id not in PILOT:
                continue
            for system in DS:
                if system not in args.systems:
                    continue
                jobs.append((domain, task_id, system))
            if task_id in SMOL_TASKS:
                for system in SMOL:
                    if system not in args.systems:
                        continue
                    jobs.append((domain, task_id, system))
    if not jobs:
        parser.error("No jobs selected")
    if args.systems == DS + SMOL:
        assert len(jobs) == (18 if args.plan == "pilot" else 144)
    if args.dry_run:
        reusable = reusable_runs(args.reuse_batch, jobs) if args.reuse_batch else {}
        for domain, task_id, system in jobs:
            print("REUSE" if (task_id, system) in reusable else "RUN", domain, task_id, system)
        print(f"Planned {len(jobs)} runs: {len(reusable)} reused, {len(jobs)-len(reusable)} new")
        return

    batch = ROOT / "experiment_runs" / args.batch
    if batch.exists() and not args.resume:
        parser.error("Batch exists; choose a new name or pass --resume")
    batch.mkdir(parents=True, exist_ok=True)
    if not (batch / "batch_manifest.json").exists():
        snap = batch / "source_snapshot"
        for relative in SNAPSHOT:
            target = snap / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(batch / "pip_freeze.txt").open("w"), check=True)
        (batch / "batch_manifest.json").write_text(json.dumps({"plan": args.plan, "jobs": len(jobs), "created_at": datetime.now().isoformat(), "python": sys.version, "source_sha256": {p: sha(ROOT / p) for p in SNAPSHOT}, "workload_sha256": {d: sha(ROOT / "workload" / f"{d}.json") for d in DS_TASKS}}, indent=2))
    elif json.loads((batch / "batch_manifest.json").read_text())["plan"] != args.plan:
        parser.error("Existing batch has a different plan")

    reusable = reusable_runs(args.reuse_batch, jobs) if args.reuse_batch else {}

    for index, (domain, task_id, system) in enumerate(jobs, 1):
        run = batch / task_id / system
        manifest_path = run / "manifest.json"
        if manifest_path.exists() and args.resume:
            status = json.loads(manifest_path.read_text()).get("status")
            if status == "evaluated":
                print(f"SKIP {index}/{len(jobs)} {task_id} {system}: {status}", flush=True)
                continue
            # Preserve every failed/interrupted attempt before retrying it.
            old_attempt = batch / "_attempts" / task_id / system / datetime.now().strftime("%Y%m%d_%H%M%S")
            old_attempt.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run), str(old_attempt))
            print(f"RETRY {task_id} {system}; previous attempt: {old_attempt}", flush=True)
        if (task_id, system) in reusable:
            source_run = ROOT / "experiment_runs" / reusable[(task_id, system)] / task_id / system
            shutil.copytree(source_run, run)
            manifest = json.loads((run / "manifest.json").read_text())
            manifest["imported_from"] = str(source_run)
            (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
            write_summary(batch)
            print(f"REUSE {index}/{len(jobs)} {task_id} {system}", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=False)
        workload_name = f"{args.batch}-{task_id}"
        temp_workload = ROOT / "workload" / f"{workload_name}.json"
        if temp_workload.exists():
            parser.error(f"Temporary workload already exists: {temp_workload}")
        temp_workload.write_text(json.dumps([source[domain][task_id]], ensure_ascii=False, indent=2))
        shutil.copy2(temp_workload, run / "workload.json")
        scratch = ROOT / "system_scratch" / system / task_id
        if scratch.exists():
            shutil.copytree(scratch, run / "preexisting_scratch")
            shutil.rmtree(scratch)
        command = [sys.executable, "-u", "evaluate.py", "--sut", system, "--workload", workload_name, "--dataset", domain, "--result_directory", str(run / "results"), "--num_workers", "1"]
        manifest = {"task_id": task_id, "domain": domain, "system": system, "command": command, "started_at": datetime.now().isoformat(), "status": "running"}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"RUN {index}/{len(jobs)} {task_id} {system}", flush=True)
        interrupted = False
        try:
            with (run / "run.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            manifest["exit_code"] = result.returncode
        except subprocess.TimeoutExpired:
            manifest["status"] = "timeout"
        except KeyboardInterrupt:
            manifest["status"] = "interrupted"
            interrupted = True
        except Exception as exc:
            manifest["status"] = "exception"
            manifest["exception"] = repr(exc)
        finally:
            if scratch.exists():
                shutil.copytree(scratch, run / "scratch")
            temp_workload.unlink(missing_ok=True)
            measures = list((run / "results" / system).glob("*measures*.csv"))
            metrics = {}
            for path in measures:
                with path.open(newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("task_id") == task_id:
                            metrics[row["metric"]] = row["value"]
            manifest["metrics"] = metrics
            manifest["measures_files"] = [str(p.relative_to(run)) for p in measures]
            if manifest["status"] == "running":
                manifest["status"] = "evaluated" if manifest.get("exit_code") == 0 and measures else "finished_without_measures"
            manifest["finished_at"] = datetime.now().isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2))
            write_summary(batch)
        if interrupted:
            raise KeyboardInterrupt
    print(f"Archived {len(jobs)} planned runs in {batch}")


def write_summary(batch):
    rows = []
    for path in sorted(batch.glob("*/*/manifest.json")):
        m = json.loads(path.read_text())
        rows.append({"task_id": m["task_id"], "domain": m["domain"], "system": m["system"], "status": m["status"], "exit_code": m.get("exit_code"), "main_metric": next((m["metrics"].get(k) for k in ["success", "f1", "f1_approximate", "rae_score", "llm_paraphrase"] if k in m.get("metrics", {})), None), "llm_code_eval": m.get("metrics", {}).get("llm_code_eval"), "run_path": str(path.parent)})
    with (batch / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task_id", "domain", "system", "status", "exit_code", "main_metric", "llm_code_eval", "run_path"])
        writer.writeheader()
        writer.writerows(rows)


def reusable_runs(batch_names, jobs):
    accepted = {}
    for batch_name in batch_names or []:
        source_batch = ROOT / "experiment_runs" / batch_name
        manifest_path = source_batch / "batch_manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"Reuse batch lacks batch_manifest.json: {source_batch}")
        old = json.loads(manifest_path.read_text())
        for domain, task_id, system in jobs:
            run = source_batch / task_id / system
            manifest = run / "manifest.json"
            if not manifest.exists():
                continue
            # Compare all captured code relevant to this SUT and the evaluator.
            for relative, expected in old["source_sha256"].items():
                if relative.startswith("scripts/"):
                    continue
                if system in SMOL and relative.startswith("systems/dsguru/"):
                    continue
                if system in DS and relative.startswith("systems/smolagents/"):
                    continue
                if sha(ROOT / relative) != expected:
                    raise ValueError(f"Code changed since {batch_name}: {relative}")
            if sha(ROOT / "workload" / f"{domain}.json") != old["workload_sha256"][domain]:
                raise ValueError(f"Workload changed since {batch_name}: {domain}")
            data = json.loads(manifest.read_text())
            if data.get("status") == "evaluated" and data.get("exit_code") == 0 and data.get("measures_files"):
                key = (task_id, system)
                if key in accepted:
                    raise ValueError(f"Duplicate reusable run for {key}")
                accepted[key] = batch_name
    return accepted


if __name__ == "__main__":
    main()
