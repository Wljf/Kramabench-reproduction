#!/usr/bin/env python3
"""Extract a review worksheet from an archived gold_wrong batch; no model calls."""
import argparse
import csv
import json
from pathlib import Path

from benchmark.metrics import Success

ROOT = Path(__file__).resolve().parents[1]
CORRECTED = {
    "archeology-hard-1": 8478.1602,
    "archeology-hard-2": 49.75,
    "archeology-easy-4": 142618.4261,
    "biomedical-hard-5": 1.6563,
    "legal-hard-1": 12751.9643,
    "legal-hard-24": "Los Angeles-Long Beach-Anaheim, CA Metropolitan Statistical Area",
}


def one(run):
    manifest = json.loads((run / "manifest.json").read_text())
    task = json.loads((run / "workload.json").read_text())[0]
    caches = list((run / "results" / manifest["system"] / "response_cache" / "tasks").glob("*.json"))
    response = json.loads(caches[0].read_text()) if len(caches) == 1 else {}
    output = response.get("model_output")
    answer = output.get("answer") if isinstance(output, dict) else None
    raw_judge = manifest.get("metrics", {}).get("llm_code_eval")
    try:
        steps = json.loads(json.loads(raw_judge))
    except (TypeError, ValueError):
        steps = []
    errors = [p for p in (run / "scratch").rglob("errors-*.txt") if p.stat().st_size]
    code = response.get("code")
    return {
        "task_id": task["id"], "system": manifest["system"],
        "answer": json.dumps(answer, ensure_ascii=False),
        "original_gold": json.dumps(task["answer"], ensure_ascii=False),
        "corrected_gold": json.dumps(CORRECTED[task["id"]], ensure_ascii=False),
        "original_score": Success()(answer, task["answer"])[0],
        "corrected_score": Success()(answer, CORRECTED[task["id"]])[0],
        "score_changed": int(Success()(answer, task["answer"])[0] != Success()(answer, CORRECTED[task["id"]])[0]),
        "pipeline_covered": sum(x is True for x in steps),
        "pipeline_total": len(steps),
        "code_chars": len(code) if isinstance(code, str) else 0,
        "error_files": len(errors),
        "error_paths": " | ".join(str(p.relative_to(run)) for p in errors),
        "run_path": str(run),
        "primary_failure_stage_MANUAL": "",
        "semantic_error_MANUAL": "",
        "evidence_note_MANUAL": "",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", default="gold_wrong_full_20261122")
    args = p.parse_args()
    batch = ROOT / "experiment_runs" / args.batch
    runs = sorted(p.parent for p in batch.glob("*/*/manifest.json"))
    if len(runs) != 36:
        p.error(f"Expected 36 archived runs, found {len(runs)}")
    rows = [one(run) for run in runs]
    dest = batch / "process_audit_template.csv"
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {dest}")
    print(f"Score changes: {sum(r['score_changed'] for r in rows)}")
    print(f"Runs with nonempty error files: {sum(r['error_files'] > 0 for r in rows)}")


if __name__ == "__main__":
    main()
