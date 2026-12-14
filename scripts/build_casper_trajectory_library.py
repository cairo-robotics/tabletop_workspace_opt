#!/usr/bin/env python3
"""Build reusable goal-normalized joystick trajectories from CASPER observations."""

import argparse
import json
import math
import os
import sys
from collections import Counter

from casper_offline_common import (
    PICK_IDS,
    candidate_positions,
    layout_fingerprint,
    normalize_trajectory,
    read_jsonl,
    trajectory_points,
    write_jsonl,
)


def target_id(row):
    for key in ("correct_candidate_id", "intended_candidate_id", "terminal_candidate_id", "selected_candidate_id"):
        value = str(row.get(key) or "").strip()
        if value in PICK_IDS:
            return value
    return ""


def build(rows, min_displacement_m, min_points, min_start_distance_m,
          min_progress_m, max_path_efficiency):
    best = {}
    skipped = Counter()
    for row in rows:
        target = target_id(row)
        candidates = row.get("candidates") or []
        positions = candidate_positions(candidates)
        history = row.get("trajectory_history") or []
        points = trajectory_points(history)
        if target not in positions or len(points) < min_points:
            skipped["missing_target_or_short_history"] += 1
            continue
        displacement = math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
        if displacement < min_displacement_m:
            skipped["displacement_low"] += 1
            continue
        target_xy = positions[target]
        start_distance = math.hypot(points[0][0] - target_xy[0], points[0][1] - target_xy[1])
        end_distance = math.hypot(points[-1][0] - target_xy[0], points[-1][1] - target_xy[1])
        path_length = sum(
            math.hypot(second[0] - first[0], second[1] - first[1])
            for first, second in zip(points, points[1:])
        )
        if start_distance < min_start_distance_m:
            skipped["starts_at_target"] += 1
            continue
        if start_distance - end_distance < min_progress_m:
            skipped["insufficient_target_progress"] += 1
            continue
        path_efficiency = path_length / max(start_distance, 1e-9)
        if path_efficiency > max_path_efficiency:
            skipped["path_efficiency_high"] += 1
            continue
        normalized = normalize_trajectory(history, target_xy)
        if normalized is None:
            skipped["normalization_failed"] += 1
            continue
        context = row.get("trial_context") or {}
        trial_key = str(row.get("trial_key") or context.get("trial_id") or "").strip()
        key = (row["_source_path"], trial_key or target, target)
        primitive = dict(normalized)
        primitive.update(
            {
                "version": "casper_trajectory_primitive_v1",
                "primitive_id": "{}:{}:{}".format(os.path.basename(row["_source_path"]), row["_line_no"], target),
                "target_candidate_id": target,
                "target_object_name": next((str(c.get("object_name") or "") for c in candidates if str(c.get("candidate_id")) == target), ""),
                "layout_fingerprint": layout_fingerprint(candidates),
                "source_observation_jsonl": row["_source_path"],
                "source_line_no": row["_line_no"],
                "source_trial_key": trial_key,
                "source_save_reason": str(row.get("save_reason") or ""),
                "observed_displacement_m": displacement,
                "source_start_distance_m": start_distance,
                "source_end_distance_m": end_distance,
                "source_progress_m": start_distance - end_distance,
                "source_path_length_m": path_length,
                "source_path_efficiency": path_efficiency,
            }
        )
        previous = best.get(key)
        if previous is None or primitive["observed_displacement_m"] > previous["observed_displacement_m"]:
            best[key] = primitive
    return sorted(best.values(), key=lambda item: item["primitive_id"]), dict(skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation-jsonl", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", default="")
    parser.add_argument("--min-displacement-m", type=float, default=0.02)
    parser.add_argument("--min-points", type=int, default=8)
    parser.add_argument("--min-start-distance-m", type=float, default=0.05)
    parser.add_argument("--min-progress-m", type=float, default=0.02)
    parser.add_argument("--max-path-efficiency", type=float, default=2.0)
    args = parser.parse_args()
    rows = read_jsonl(args.observation_jsonl)
    primitives, skipped = build(
        rows,
        max(0.0, args.min_displacement_m),
        max(2, args.min_points),
        max(0.0, args.min_start_distance_m),
        max(0.0, args.min_progress_m),
        max(1.0, args.max_path_efficiency),
    )
    if not primitives:
        raise RuntimeError("no usable pick trajectories found")
    write_jsonl(args.output, primitives)
    metadata = {
        "version": "casper_trajectory_library_v1",
        "source_rows": len(rows),
        "primitives": len(primitives),
        "skipped_rows": sum(skipped.values()),
        "skip_reasons": skipped,
        "targets": sorted(set(item["target_candidate_id"] for item in primitives)),
        "layouts": len(set(item["layout_fingerprint"] for item in primitives)),
        "output": os.path.abspath(os.path.expanduser(args.output)),
    }
    if args.metadata_output:
        path = os.path.abspath(os.path.expanduser(args.metadata_output))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
