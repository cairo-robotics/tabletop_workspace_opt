#!/usr/bin/env python3
"""Transplant recorded user trajectories into a layout and render CASPER prompts."""

import argparse
import collections
import json
import math
import os
import sys

from casper_offline_common import PICK_IDS, load_layout, read_jsonl, transplant_trajectory, write_jsonl
from render_casper_visual_prompts import render_semantic_map


def evenly_spaced_indices(length, count):
    if length <= 0:
        return []
    count = max(1, min(int(count), length))
    if count == 1:
        return [length - 1]
    return sorted(set(int(round(index * (length - 1) / float(count - 1))) for index in range(count)))


def motion_spaced_indices(trajectory, count):
    """Subsample by cumulative XY motion so initial dwell is not duplicated."""
    if not trajectory:
        return []
    cumulative = [0.0]
    previous = trajectory[0].get("ee_position") or trajectory[0]
    for sample in trajectory[1:]:
        current = sample.get("ee_position") or sample
        cumulative.append(
            cumulative[-1]
            + math.hypot(
                float(current.get("x", 0.0)) - float(previous.get("x", 0.0)),
                float(current.get("y", 0.0)) - float(previous.get("y", 0.0)),
            )
        )
        previous = current
    total = cumulative[-1]
    if total < 1e-6:
        return evenly_spaced_indices(len(trajectory), count)
    count = max(1, min(int(count), len(trajectory)))
    if count == 1:
        return [len(trajectory) - 1]
    selected = []
    for step in range(count):
        target = total * step / float(count - 1)
        index = min(range(len(cumulative)), key=lambda idx: abs(cumulative[idx] - target))
        selected.append(index)
    selected[-1] = len(trajectory) - 1
    return sorted(set(selected))


def truncate_trajectory_at_progress(trajectory, fraction):
    """Return a trajectory prefix ending near a cumulative XY-motion fraction."""
    if len(trajectory) < 2:
        return trajectory[:]
    fraction = max(0.0, min(1.0, float(fraction)))
    cumulative = [0.0]
    previous = trajectory[0].get("ee_position") or trajectory[0]
    for sample in trajectory[1:]:
        current = sample.get("ee_position") or sample
        cumulative.append(
            cumulative[-1]
            + math.hypot(
                float(current.get("x", 0.0)) - float(previous.get("x", 0.0)),
                float(current.get("y", 0.0)) - float(previous.get("y", 0.0)),
            )
        )
        previous = current
    if cumulative[-1] < 1e-9:
        index = max(1, int(round(fraction * (len(trajectory) - 1))))
    else:
        target = fraction * cumulative[-1]
        index = min(range(1, len(cumulative)), key=lambda idx: abs(cumulative[idx] - target))
    return trajectory[: index + 1]


def select_primitives(primitives, limit, mode="balanced"):
    """Select a deterministic, source-target-diverse trajectory subset."""
    if limit <= 0 or limit >= len(primitives):
        return primitives[:]
    if mode == "prefix":
        return primitives[:limit]

    groups = collections.OrderedDict()
    for primitive in primitives:
        source_target = str(primitive.get("target_candidate_id") or "unknown")
        groups.setdefault(source_target, []).append(primitive)

    selected = []
    depth = 0
    while len(selected) < limit:
        added = False
        for group in groups.values():
            if depth < len(group):
                selected.append(group[depth])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def make_replays(
    primitives,
    objects,
    start_xy,
    target_ids,
    max_primitives_per_target,
    primitive_selection="balanced",
    progress_fractions=(1.0,),
):
    positions = {
        str(item["candidate_id"]): (float(item["position"]["x"]), float(item["position"]["y"]))
        for item in objects
    }
    selected = select_primitives(primitives, max_primitives_per_target, primitive_selection)
    rows = []
    for target_id in target_ids:
        if target_id not in positions:
            continue
        count = 0
        for primitive in selected:
            full_trajectory = transplant_trajectory(primitive, start_xy, positions[target_id])
            if len(full_trajectory) < 2:
                continue
            for progress_fraction in progress_fractions:
                trajectory = truncate_trajectory_at_progress(full_trajectory, progress_fraction)
                progress_label = int(round(100.0 * float(progress_fraction)))
                rows.append(
                    {
                        "version": "casper_counterfactual_replay_v2",
                        "episode_id": "{}__target_{}__progress_{:03d}".format(
                            primitive["primitive_id"].replace(":", "_"), target_id, progress_label
                        ),
                        "source_primitive_id": primitive["primitive_id"],
                        "source_target_candidate_id": primitive.get("target_candidate_id"),
                        "correct_candidate_id": target_id,
                        "intended_candidate_id": target_id,
                        "trajectory_progress_fraction": float(progress_fraction),
                        "full_trajectory_points": len(full_trajectory),
                        "observed_trajectory_points": len(trajectory),
                        "task_type": "select_sandwich_item",
                        "candidates": objects,
                        "trajectory_history": trajectory,
                        "semantic_workspace_bounds": {"x_min": 0.20, "x_max": 0.90, "y_min": -0.40, "y_max": 0.45},
                    }
                )
            count += 1
    return rows


def render_rows(rows, frame_dir, history_frames, size_px):
    os.makedirs(frame_dir, exist_ok=True)
    for row_index, row in enumerate(rows, 1):
        trajectory = row["trajectory_history"]
        image_paths = []
        for frame_index in motion_spaced_indices(trajectory, history_frames):
            render_row = dict(row)
            render_row["trajectory_history"] = trajectory[: frame_index + 1]
            render_row["_line_no"] = row_index * 100 + frame_index
            render_row["image_path"] = "{}_frame_{:03d}.jpg".format(row["episode_id"], frame_index)
            image_path = render_semantic_map(
                render_row,
                frame_dir,
                size_px=size_px,
                label_mode="id",
                region_mode="ellipse",
                draw_trajectory=True,
            )
            if image_path:
                image_paths.append(image_path)
        row["image_history_paths"] = image_paths
        row["semantic_map_path"] = image_paths[-1] if image_paths else ""
        row["image_path"] = row["semantic_map_path"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-library", required=True)
    parser.add_argument("--layout-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame-dir", required=True)
    parser.add_argument("--target-ids", default=",".join(PICK_IDS))
    parser.add_argument("--max-primitives-per-target", type=int, default=10)
    parser.add_argument(
        "--primitive-selection",
        choices=("balanced", "prefix"),
        default="balanced",
        help="How to select source trajectories. balanced avoids source-target bias; prefix reproduces legacy replay sets.",
    )
    parser.add_argument("--history-frames", type=int, default=6)
    parser.add_argument(
        "--progress-fractions",
        default="1.0",
        help="Comma-separated cumulative motion fractions at which to render a replay episode.",
    )
    parser.add_argument("--semantic-map-size", type=int, default=512)
    parser.add_argument("--prompt-style", default="realtime_motion")
    parser.add_argument("--prompt-geometry-mode", default="relative_only")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    primitives = read_jsonl([args.trajectory_library])
    layout, objects, start_xy = load_layout(args.layout_json)
    targets = [value.strip() for value in args.target_ids.split(",") if value.strip()]
    progress_fractions = sorted(set(
        max(0.0, min(1.0, float(value.strip())))
        for value in args.progress_fractions.split(",")
        if value.strip()
    ))
    if not progress_fractions:
        raise ValueError("--progress-fractions must contain at least one value")
    rows = make_replays(
        primitives,
        objects,
        start_xy,
        targets,
        max(0, args.max_primitives_per_target),
        primitive_selection=args.primitive_selection,
        progress_fractions=progress_fractions,
    )
    for row in rows:
        row["prompt_style"] = args.prompt_style
        row["prompt_geometry_mode"] = args.prompt_geometry_mode
        row["prompt_image_mode"] = "semantic_only"
    if not args.no_render:
        render_rows(rows, os.path.abspath(os.path.expanduser(args.frame_dir)), args.history_frames, args.semantic_map_size)
    write_jsonl(args.output, rows)
    summary = {
        "version": "casper_counterfactual_replay_set_v2",
        "layout": os.path.abspath(os.path.expanduser(args.layout_json)),
        "source_condition_id": layout.get("condition_id", ""),
        "episodes": len(rows),
        "primitive_selection": args.primitive_selection,
        "progress_fractions": progress_fractions,
        "targets": targets,
        "rendered": not args.no_render,
        "output": os.path.abspath(os.path.expanduser(args.output)),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
