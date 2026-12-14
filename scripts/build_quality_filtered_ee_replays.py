#!/usr/bin/env python3
"""Build one quality-filtered recorded EE replay per real sandwich-selection trial."""

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
from build_real_user_trajectory_library import build_template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default=os.path.join(
        PROJECT_ROOT, "results", "casper_layout_calibration", "physical"))
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "real_user_replay", "quality_filtered_ee_replays.jsonl"))
    parser.add_argument("--report", default=os.path.join(
        PROJECT_ROOT, "results", "real_user_replay", "quality_report.json"))
    parser.add_argument("--minimum-displacement-m", type=float, default=0.03)
    parser.add_argument("--minimum-path-efficiency", type=float, default=0.40)
    parser.add_argument("--minimum-duration-sec", type=float, default=0.25)
    parser.add_argument("--maximum-duration-sec", type=float, default=20.0)
    args = parser.parse_args()

    grouped = defaultdict(list)
    input_files = sorted(glob.glob(os.path.join(args.input_root, "**", "observations.jsonl"), recursive=True))
    for path in input_files:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                trial_key = str(row.get("trial_key") or "")
                target_id = str(row.get("intended_candidate_id") or row.get("correct_candidate_id") or "")
                if (trial_key and target_id in {"30", "31", "32", "33", "34", "35", "36"}
                        and row.get("trajectory_history")):
                    grouped[(trial_key, target_id)].append((path, row))

    accepted, rejected = [], Counter()
    for (trial_key, grouped_target_id), candidates in sorted(grouped.items()):
        task_phase = trial_key.split("::")[-1]
        if task_phase != "select_sandwich_item":
            rejected["not_sandwich_selection"] += 1
            continue
        viable = []
        for path, row in candidates:
            target_id = str(row.get("intended_candidate_id") or row.get("correct_candidate_id") or "")
            if target_id not in {"30", "31", "32", "33", "34", "35", "36"}:
                continue
            template = build_template(row, os.path.relpath(path, args.input_root), minimum_points=5)
            if template is not None:
                viable.append((template["displacement_m"], template, row, target_id))
        if not viable:
            rejected["missing_explicit_target_or_history"] += 1
            continue
        _, template, row, target_id = max(viable, key=lambda item: item[0])
        if target_id != grouped_target_id:
            raise RuntimeError("target grouping mismatch")
        efficiency = template["displacement_m"] / max(template["path_length_m"], 1e-12)
        reason = None
        if template["displacement_m"] < args.minimum_displacement_m:
            reason = "too_little_displacement"
        elif efficiency < args.minimum_path_efficiency:
            reason = "low_path_efficiency"
        elif not args.minimum_duration_sec <= template["duration_sec"] <= args.maximum_duration_sec:
            reason = "duration_out_of_range"
        if reason:
            rejected[reason] += 1
            continue
        template.update({
            "schema_version": 2, "replay_type": "recorded_ee_proxy",
            "trial_key": trial_key, "goal_candidate_id": target_id,
            "path_efficiency": float(efficiency),
            "quality_filter": "sandwich_selection_explicit_target_motion_v1",
            "source_control_phase": row.get("control_phase", ""),
            "source_execution_state": row.get("execution_state", ""),
            "source_trajectory_frozen": bool(row.get("trajectory_freeze_reason")),
        })
        accepted.append(template)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    target_counts = Counter(row["goal_candidate_id"] for row in accepted)
    report = {
        "schema_version": 1, "replay_type": "recorded_ee_proxy",
        "input_root": os.path.abspath(args.input_root), "input_files": len(input_files),
        "trial_groups": len(grouped), "accepted_replays": len(accepted),
        "target_counts": dict(sorted(target_counts.items())),
        "missing_target_ids": sorted({"30", "31", "32", "33", "34", "35", "36"} - set(target_counts)),
        "rejected": dict(sorted(rejected.items())),
        "thresholds": {
            "minimum_displacement_m": args.minimum_displacement_m,
            "minimum_path_efficiency": args.minimum_path_efficiency,
            "minimum_duration_sec": args.minimum_duration_sec,
            "maximum_duration_sec": args.maximum_duration_sec,
        },
        "output": os.path.abspath(args.output),
    }
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
