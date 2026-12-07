#!/usr/bin/env python3
"""Offline IOR precheck: inspect source relations and archive evidence, no model/scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from systems.dsguru.checks.profiler import profile_file
from systems.dsguru.checks.relation_planner import expand_candidates, propose_plan, validate_plan
from systems.dsguru.checks.retrieval import rank_candidates

ROOT = Path(__file__).resolve().parents[1]
TASKS = (("wildfire", "wildfire-hard-6"), ("legal", "legal-hard-2"))
SOURCES = ("systems/dsguru/checks/schemas.py", "systems/dsguru/checks/profiler.py",
           "systems/dsguru/checks/retrieval.py", "systems/dsguru/checks/relation_planner.py",
           "systems/dsguru/checked_system.py", "systems/dsguru/baseline_system_variations.py",
           "scripts/precheck_relation_plan.py")


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.batch):
        parser.error("Invalid batch name")
    batch = ROOT / "experiment_runs" / args.batch
    if batch.exists():
        parser.error("Batch already exists; choose a fresh name")
    batch.mkdir(parents=True)
    save(batch / "manifest.json", {
        "kind": "offline_relation_precheck", "counts_as_effect_experiment": False,
        "created_at": datetime.now().isoformat(),
        "config": {"top_k": 5, "max_extra": 5, "row_budget": 24, "byte_budget": 131072},
        "source_sha256": {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES},
    })
    for domain, task_id in TASKS:
        task = next(item for item in json.loads((ROOT / "workload" / f"{domain}.json").read_text())
                    if item["id"] == task_id)
        query = task["query"]  # Only the user-facing question; no gold or reference source list.
        root = ROOT / "data" / domain / "input"
        inventory = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
        initial = rank_candidates(query, inventory, 5)
        profiles = [p for c in initial for p in profile_file(c, root, 24, 131072)]
        extra, extra_profiles, evidence = expand_candidates(query, inventory, initial, root, 24, 131072)
        profiles.extend(extra_profiles)
        plan = propose_plan(query, profiles)
        findings = validate_plan(plan, root)
        out = batch / task_id
        out.mkdir()
        save(out / "inventory.json", inventory)
        save(out / "candidates.json", [asdict(x) for x in initial + extra])
        save(out / "candidate_expansion.json", {"initial": [x.rel_path for x in initial],
                                                 "added": evidence, "budget": 5})
        save(out / "profiles.json", [asdict(x) for x in profiles])
        save(out / "relation_plan.json", asdict(plan))
        save(out / "relation_findings.json", [asdict(x) for x in findings])
        required_expansion = ("noaa_wildfires_monthly_stats.csv", "nifc_wildfires.csv") if domain == "wildfire" else ("metropolitan_statistics.html",)
        selected = {x.rel_path for x in initial + extra}
        checks = {"missing_required_candidate": [x for x in required_expansion if x not in selected],
                  "relation_edge_present": bool(plan.edges),
                  "validator_failed": [f.check_id for f in findings if f.status == "fail"],
                  "artifact_names": sorted(x.name for x in out.iterdir())}
        save(out / "precheck_status.json", checks)
        print(f"{task_id}: initial={len(initial)} expanded={len(extra)} relation={bool(plan.edges)} failures={checks['validator_failed']}")
        if checks["missing_required_candidate"] or not checks["relation_edge_present"] or checks["validator_failed"]:
            raise SystemExit(f"Precheck failed: {task_id}: {checks}")
    print(f"Archived offline precheck at {batch}")


if __name__ == "__main__":
    main()
