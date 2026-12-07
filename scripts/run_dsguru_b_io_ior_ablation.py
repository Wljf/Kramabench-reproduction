#!/usr/bin/env python3
"""Run archived, interleaved DS-Guru FewShot B, IO, IOR Full comparisons.

Pilot: two tasks x three arms x one repeat. Main: twelve fixed tasks x three
arms x three repeats. Every invocation uses a fresh single-task workload,
fresh scratch, the original scorer, and no system/evaluation cache.
"""

from __future__ import annotations

import argparse
import csv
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
ARMS = {
    "B": "BaselineLLMSystemDeepSeekFlashFewShot",
    "IO": "BaselineLLMSystemDeepSeekFlashFewShotIO",
    "IOR": "BaselineLLMSystemDeepSeekFlashFewShotIOR",
}
MAIN_TASKS = (
    ("environment", "environment-easy-5", "O-target: region present but wrong answer shape in Full"),
    ("environment", "environment-easy-2", "O-target: multi-year list delivery; I/O pilot shows variable baseline"),
    ("biomedical", "biomedical-hard-4", "I-target: multi-workbook peptide lookup; baseline score and coverage diverge"),
    ("wildfire", "wildfire-hard-6", "R-target: supported monthly-to-annual NOAA/NIFC relation; pilot case"),
    ("legal", "legal-easy-26", "positive-control: correct list in baseline; test unintended regressions"),
    ("legal", "legal-hard-2", "R-target: supported metro identity and computed-rate ranking; pilot case"),
    ("astronomy", "astronomy-easy-6", "boundary: pair answer and satellite data; R unsupported"),
    ("archeology", "archeology-easy-6", "positive-control: scalar city answer and file recall"),
    ("wildfire", "wildfire-easy-3", "boundary: geospatial files and relation; R unsupported"),
    ("environment", "environment-hard-7", "positive-control: cross-table EJ comparison; R unsupported"),
    ("biomedical", "biomedical-easy-2", "boundary: workbook/sample semantics; R unsupported"),
    ("legal", "legal-easy-3", "positive-control: numeric ratio; R unsupported"),
)
PILOT_IDS = {"wildfire-hard-6", "legal-hard-2"}
SOURCE_FILES = (
    "evaluate.py", "deepseek_config.py", "benchmark/benchmark.py",
    "benchmark/evaluator.py", "benchmark/metrics.py",
    "systems/dsguru/baseline_system.py", "systems/dsguru/baseline_system_variations.py",
    "systems/dsguru/baseline_prompts.py", "systems/dsguru/baseline_utils.py",
    "systems/dsguru/generator_utils.py", "systems/dsguru/checked_system.py",
    "systems/dsguru/checks/__init__.py", "systems/dsguru/checks/schemas.py",
    "systems/dsguru/checks/profiler.py", "systems/dsguru/checks/retrieval.py",
    "systems/dsguru/checks/validators.py", "systems/dsguru/checks/relation_planner.py",
    "scripts/run_dsguru_b_io_ior_ablation.py",
)
SCORE_METRICS = ("success", "f1", "f1_approximate", "rae_score", "llm_paraphrase")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_inventory(domain: str) -> dict[str, list[int]]:
    root = ROOT / "data" / domain / "input"
    return {str(path.relative_to(root)): [path.stat().st_size, path.stat().st_mtime_ns]
            for path in sorted(root.rglob("*")) if path.is_file()}


def read_tasks(tasks):
    domains = sorted({domain for domain, _, _ in tasks})
    sources = {domain: {item["id"]: item for item in json.loads(
        (ROOT / "workload" / f"{domain}.json").read_text(encoding="utf-8"))}
               for domain in domains}
    for domain, task_id, _ in tasks:
        if task_id not in sources[domain]:
            raise ValueError(f"Task absent from workload/{domain}.json: {task_id}")
    return sources


def plan_jobs(tasks, repeats):
    jobs = []
    rotations = (("B", "IO", "IOR"), ("IO", "IOR", "B"), ("IOR", "B", "IO"))
    for repeat in range(1, repeats + 1):
        for domain, task_id, reason in tasks:
            order = rotations[(repeat - 1) % len(rotations)]
            for arm in order:
                jobs.append((repeat, domain, task_id, reason, arm))
    return jobs


def snapshot(batch: Path, args, tasks, jobs):
    source_hashes = {name: sha256(ROOT / name) for name in SOURCE_FILES}
    domains = sorted({domain for domain, _, _ in tasks})
    manifest = {
        "phase": args.phase, "repeats": args.repeats, "pipeline_eval": args.pipeline_eval,
        "created_at": datetime.now().isoformat(),
        "python": sys.version, "systems": ARMS, "jobs": len(jobs),
        "tasks": [{"domain": d, "task_id": t, "selection_reason": r} for d, t, r in tasks],
        "scoring": "original benchmark; no caches; process artifacts retained for audit",
        "source_sha256": source_hashes,
        "workload_sha256": {d: sha256(ROOT / "workload" / f"{d}.json") for d in domains},
        "data_inventory": {d: file_inventory(d) for d in domains},
    }
    path = batch / "batch_manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for key in ("phase", "repeats", "pipeline_eval", "systems", "tasks", "source_sha256", "workload_sha256", "data_inventory"):
            if old[key] != manifest[key]:
                raise ValueError(f"Batch configuration or inputs changed: {key}; start a new batch")
        return
    snap = batch / "source_snapshot"
    for name in SOURCE_FILES:
        destination = snap / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    with (batch / "pip_freeze.txt").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def archive_existing_scratch(batch: Path, task_id: str, system: str) -> Path:
    scratch = ROOT / "system_scratch" / system / task_id
    if scratch.exists():
        previous = batch / "_preexisting_scratch" / task_id / system
        if not previous.exists():
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(scratch, previous)
        shutil.rmtree(scratch)
    return scratch


def metrics_from(run: Path, system: str, task_id: str) -> dict[str, str]:
    metrics = {}
    for path in (run / "results" / system).glob("*measures*.csv"):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["task_id"] == task_id:
                    metrics[row["metric"]] = row["value"]
    return metrics


def summarize(batch: Path) -> None:
    rows = []
    for manifest_path in sorted(batch.glob("*/rep-*/*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run = manifest_path.parent
        scratch = run / "scratch" / "_intermediate"
        pipeline_files = list(scratch.glob("pipeline-*.py"))
        check_path = scratch / "check_findings.jsonl"
        findings = []
        if check_path.exists():
            findings = [json.loads(line) for line in check_path.read_text(encoding="utf-8").splitlines() if line]
        first_output = scratch / "pipeline-0_out.json"
        first_kind = "missing"
        if first_output.exists():
            try:
                first_kind = type(json.loads(first_output.read_text(encoding="utf-8")).get("main-task")).__name__
            except (ValueError, AttributeError, TypeError):
                first_kind = "invalid_json"
        score = next((manifest.get("metrics", {}).get(key) for key in SCORE_METRICS
                      if key in manifest.get("metrics", {})), "")
        rows.append({
            "task_id": manifest["task_id"], "domain": manifest["domain"],
            "repeat": manifest["repeat"], "arm": manifest["arm"],
            "status": manifest["status"], "exit_code": manifest.get("exit_code", ""),
            "score": score, "first_answer_type": first_kind,
            "generation_attempts": len(pipeline_files),
            "check_failures": ";".join(f"{f['attempt']}:{f['check_id']}" for f in findings
                                      if f["status"] == "fail"),
            "pipeline_coverage": manifest.get("metrics", {}).get("llm_code_eval", ""),
            "token_usage": manifest.get("metrics", {}).get("token_usage_sut", ""),
            "runtime": manifest.get("metrics", {}).get("runtime", ""),
            "run_path": str(run),
        })
    columns = ("task_id", "domain", "repeat", "arm", "status", "exit_code", "score",
               "first_answer_type", "generation_attempts", "check_failures",
               "pipeline_coverage", "token_usage", "runtime", "run_path")
    with (batch / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "main"), required=True)
    parser.add_argument("--batch", required=True, help="Unique archive name within experiment_runs")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds allowed per evaluation process")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pipeline-eval", action="store_true",
                        help="Also run the original pipeline judge for all three arms")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.batch):
        parser.error("Batch name must be 1-80 letters, digits, underscores or hyphens")
    args.repeats = args.repeats or (1 if args.phase == "pilot" else 3)
    if args.repeats < 1 or args.timeout < 60:
        parser.error("repeats must be positive and timeout must be at least 60 seconds")
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        parser.error("Run with .venv-repro/bin/python")
    tasks = [item for item in MAIN_TASKS if args.phase == "main" or item[1] in PILOT_IDS]
    sources = read_tasks(tasks)
    jobs = plan_jobs(tasks, args.repeats)
    if args.dry_run:
        for repeat, domain, task_id, _, arm in jobs:
            print(f"RUN repeat={repeat} {domain} {task_id} {arm} {ARMS[arm]}")
        print(f"Planned {len(jobs)} independent Full runs")
        return
    if not (ROOT / ".env").exists() and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("DeepSeek credentials unavailable")
    batch = ROOT / "experiment_runs" / args.batch
    if batch.exists() and not args.resume:
        parser.error("Batch already exists; choose a new name or pass --resume")
    batch.mkdir(parents=True, exist_ok=True)
    snapshot(batch, args, tasks, jobs)
    for index, (repeat, domain, task_id, reason, arm) in enumerate(jobs, 1):
        system = ARMS[arm]
        run = batch / task_id / f"rep-{repeat}" / arm
        manifest_path = run / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("status") in {"evaluated", "finished_without_measures"} and args.resume:
                print(f"SKIP {index}/{len(jobs)} {task_id} rep-{repeat} {arm}", flush=True)
                continue
            previous = batch / "_attempts" / task_id / f"rep-{repeat}" / arm / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run), str(previous))
        run.mkdir(parents=True)
        workload_name = f"{args.batch}_{task_id}_r{repeat}_{arm}"
        temp_workload = ROOT / "workload" / f"{workload_name}.json"
        task_payload = json.dumps([sources[domain][task_id]], ensure_ascii=False, indent=2) + "\n"
        if temp_workload.exists() and temp_workload.read_text(encoding="utf-8") != task_payload:
            raise ValueError(f"Conflicting temporary workload: {temp_workload}")
        temp_workload.write_text(task_payload, encoding="utf-8")
        shutil.copy2(temp_workload, run / "workload.json")
        scratch = archive_existing_scratch(batch, task_id, system)
        command = [sys.executable, "-u", "evaluate.py", "--sut", system,
                   "--workload", workload_name, "--dataset", domain,
                   "--result_directory", str(run / "results"),
                   "--num_workers", "1"]
        if not args.pipeline_eval:
            command.append("--no_pipeline_eval")
        manifest = {"task_id": task_id, "domain": domain, "repeat": repeat,
                    "arm": arm, "system": system, "selection_reason": reason,
                    "command": command, "started_at": datetime.now().isoformat(), "status": "running"}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"RUN {index}/{len(jobs)} {task_id} rep-{repeat} {arm}", flush=True)
        interrupted = False
        try:
            with (run / "run.log").open("w", encoding="utf-8") as stream:
                process = subprocess.run(command, cwd=ROOT, stdout=stream,
                                         stderr=subprocess.STDOUT, timeout=args.timeout)
            manifest["exit_code"] = process.returncode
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
                shutil.rmtree(scratch)
            temp_workload.unlink(missing_ok=True)
            manifest["metrics"] = metrics_from(run, system, task_id)
            if manifest["status"] == "running":
                manifest["status"] = "evaluated" if manifest.get("exit_code") == 0 and manifest["metrics"] else "finished_without_measures"
            manifest["finished_at"] = datetime.now().isoformat()
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            summarize(batch)
        if interrupted:
            raise KeyboardInterrupt
    print(f"Archived {len(jobs)} planned runs in {batch}")


if __name__ == "__main__":
    main()
