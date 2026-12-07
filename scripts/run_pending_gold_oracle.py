#!/usr/bin/env python3
"""Run selected, still-missing Gold/Oracle diagnostics without repeating completed cases.

The mandatory jobs complete the three smolagents variants for wildfire-hard-6.
The optional DS-Guru job makes legal-easy-26 a same-task Gold/Oracle comparison.
This script delegates each isolated run to run_gold_oracle_check.py.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_gold_oracle_check.py"
JOBS = [
    ("wildfire-hard-6", "SmolagentsDeepResearchDeepSeekFlash", "dr"),
    ("wildfire-hard-6", "SmolagentsReflexionDeepSeekFlash", "reflexion"),
    ("wildfire-hard-6", "SmolagentsPDTDeepSeekFlash", "pdt"),
]
OPTIONAL = ("legal-easy-26", "BaselineLLMSystemDeepSeekFlashFewShot", "ds_fewshot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-prefix", required=True, help="Unique archive prefix, e.g. gold_oracle_gap_20261204")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if Path(sys.executable).resolve() != (ROOT / ".venv-repro/bin/python").resolve():
        parser.error("Use .venv-repro/bin/python")
    if not args.batch_prefix.replace("_", "").replace("-", "").isalnum():
        parser.error("Batch prefix may contain only letters, digits, '-' and '_'")
    jobs = JOBS + ([OPTIONAL] if args.include_optional else [])
    for i, (task, sut, tag) in enumerate(jobs, 1):
        batch = f"{args.batch_prefix}_{tag}"
        manifest_path = ROOT / "experiment_runs" / batch / task / sut / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("status") == "evaluated":
                print(f"SKIP {i}/{len(jobs)} {task} {sut}: evaluated", flush=True)
                continue
            parser.error(f"Incomplete archive exists: {manifest_path}. Use a new batch prefix to preserve it.")
        command = [sys.executable, str(RUNNER), "--task", task, "--sut", sut,
                   "--batch", batch, "--timeout", str(args.timeout)]
        print(f"{'PLAN' if args.dry_run else 'RUN'} {i}/{len(jobs)} {task} {sut}", flush=True)
        if args.dry_run:
            print(" ".join(command), flush=True)
            continue
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "evaluated":
            raise SystemExit(f"Run incomplete: {manifest_path}")
    print("Planned diagnostics checked.")


if __name__ == "__main__":
    main()
