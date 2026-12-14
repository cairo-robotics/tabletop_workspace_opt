#!/usr/bin/env python3
"""Build layout-portable virtual-user templates from real EE trajectories."""

import argparse
import glob
import json
import math
import os

import numpy as np


def rows_from_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def candidate_id(row):
    for key in ("intended_candidate_id", "terminal_candidate_id", "correct_candidate_id", "selected_candidate_id"):
        value = str(row.get(key) or "").strip()
        if value:
            return value, key
    value = str(row.get("top_goal_label") or "").strip()
    return (value, "top_goal_label") if value else ("", "trajectory_endpoint")


def build_template(row, source, minimum_points):
    history = list(row.get("trajectory_history") or [])
    if len(history) < minimum_points:
        return None
    xyz = np.asarray([
        [point["ee_position"][axis] for axis in ("x", "y", "z")]
        for point in history
    ], dtype=float)
    stamps = np.asarray([point.get("stamp", index) for index, point in enumerate(history)], dtype=float)
    goal_id, goal_source = candidate_id(row)
    candidates = {str(item.get("candidate_id")): item for item in (row.get("candidates") or [])}
    target = None
    if goal_id in candidates:
        position = candidates[goal_id].get("position") or {}
        if all(axis in position for axis in ("x", "y", "z")):
            target = np.asarray([position[axis] for axis in ("x", "y", "z")], dtype=float)
    reference = target - xyz[0] if target is not None else xyz[-1] - xyz[0]
    reference_xy = reference[:2]
    norm_xy = float(np.linalg.norm(reference_xy))
    if norm_xy < 1e-5:
        return None
    forward = reference_xy / norm_xy
    lateral = np.array([-forward[1], forward[0]])
    delta_xy = xyz[:, :2] - xyz[0, :2]
    duration = max(float(stamps[-1] - stamps[0]), 1e-6)
    scale = max(norm_xy, float(np.linalg.norm(xyz[-1, :2] - xyz[0, :2])), 1e-6)
    normalized = np.column_stack((delta_xy @ forward, delta_xy @ lateral)) / scale
    dt = np.diff(stamps)
    distances = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    valid = dt > 1e-6
    speeds = distances[valid] / dt[valid]
    return {
        "source": source,
        "image_path": row.get("image_path", ""),
        "execution_state": row.get("execution_state", ""),
        "control_phase": row.get("control_phase", ""),
        "goal_candidate_id": goal_id,
        "goal_source": goal_source,
        "has_explicit_goal_position": target is not None,
        "duration_sec": duration,
        "path_length_m": float(np.sum(distances)),
        "displacement_m": float(np.linalg.norm(xyz[-1] - xyz[0])),
        "mean_speed_mps": float(np.mean(speeds)) if len(speeds) else 0.0,
        "normalized_xy": [[float(x), float(y)] for x, y in normalized],
        "normalized_time": [float((stamp - stamps[0]) / duration) for stamp in stamps],
        "z_offset_m": [float(value - xyz[0, 2]) for value in xyz[:, 2]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="results/casper_layout_calibration/physical")
    parser.add_argument("--output", default="results/real_trial_audit/trajectory_library.jsonl")
    parser.add_argument("--minimum-points", type=int, default=5)
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.input_root, "**", "observations.jsonl"), recursive=True))
    templates = []
    for path in paths:
        for row in rows_from_jsonl(path):
            template = build_template(row, os.path.relpath(path, args.input_root), args.minimum_points)
            if template is not None:
                templates.append(template)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for template in templates:
            handle.write(json.dumps(template, sort_keys=True) + "\n")
    by_phase = {}
    for phase in sorted({item["control_phase"] for item in templates}):
        selected = [item for item in templates if item["control_phase"] == phase]
        by_phase[phase] = {
            "count": len(selected),
            "median_duration_sec": float(np.median([item["duration_sec"] for item in selected])),
            "median_speed_mps": float(np.median([item["mean_speed_mps"] for item in selected])),
        }
    print(json.dumps({"templates": len(templates), "by_control_phase": by_phase,
                      "output": os.path.abspath(args.output)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
