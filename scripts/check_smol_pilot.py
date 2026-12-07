#!/usr/bin/env python3
"""Read-only integrity check for three smolagents variants in a pilot batch."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["astronomy-easy-6", "environment-easy-2", "wildfire-hard-6"]
SYSTEMS = ["SmolagentsDeepResearchDeepSeekFlash", "SmolagentsReflexionDeepSeekFlash", "SmolagentsPDTDeepSeekFlash"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", required=True)
    args = p.parse_args()
    batch = ROOT / "experiment_runs" / args.batch
    print("task,system,status,answer_present,pipeline_present,judge_valid,pdt_files_present")
    for task in TASKS:
        for system in SYSTEMS:
            run = batch / task / system
            if not (run / "manifest.json").exists():
                print(f"{task},{system},MISSING,false,false,false,false")
                continue
            manifest = json.loads((run / "manifest.json").read_text())
            caches = list((run / "results" / system / "response_cache" / "tasks").glob("*.json"))
            response = json.loads(caches[0].read_text()) if len(caches) == 1 else {}
            output = response.get("model_output")
            answer = output.get("answer") if isinstance(output, dict) else None
            answer_ok = answer is not None and str(answer).strip() not in {"", "Failed to read answer."} and not str(answer).startswith("SYSTEM_ERROR")
            code = response.get("code")
            code_ok = isinstance(code, str) and bool(code.strip()) and code.strip() not in {"N/A", "Failed to read pipeline code."}
            raw = manifest.get("metrics", {}).get("llm_code_eval")
            try:
                judge = json.loads(json.loads(raw))
                step_count = len(json.loads((run / "workload.json").read_text())[0]["subtasks"])
                judge_ok = len(judge) == step_count and int(manifest["metrics"].get("token_usage_pipeline_eval", 0)) > 0
            except (TypeError, ValueError, KeyError):
                judge_ok = False
            files_ok = True
            if system == "SmolagentsPDTDeepSeekFlash":
                base = run / "scratch" / "_intermediate"
                files_ok = (base / "answer.txt").is_file() and (base / "pipeline_code.py").is_file()
                if files_ok:
                    files_ok = (base / "answer.txt").stat().st_size > 0 and (base / "pipeline_code.py").stat().st_size > 0
            print(f"{task},{system},{manifest['status']},{str(answer_ok).lower()},{str(code_ok).lower()},{str(judge_ok).lower()},{str(files_ok).lower()}")


if __name__ == "__main__":
    main()
