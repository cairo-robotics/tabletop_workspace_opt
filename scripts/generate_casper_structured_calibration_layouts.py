#!/usr/bin/env python3
"""Generate practical non-radial calibration layouts for CASPER experiments."""

import argparse
import itertools
import json
import math
import os
import sys

from extract_casper_layout_features import _angle_deg, _layout_objects, _resolve_start, extract_features
from generate_casper_calibration_layouts import _design_features, _is_label_safe
from generate_casper_pilot_layout import _as_layout, _feature_args, _valid


CONDITIONS = (
    ("two_rows_natural", "two_rows", "natural"),
    ("staggered_natural", "staggered", "natural"),
    ("columns_primary_dense", "columns", "primary_dense"),
    ("depth_bands_primary_isolated", "depth_bands", "primary_isolated"),
    ("staggered_bread_close", "staggered", "bread_close"),
    ("two_rows_bread_separated", "two_rows", "bread_separated"),
)


def _linspace(low, high, count):
    if count == 1:
        return [(low + high) / 2.0]
    return [low + index * (high - low) / float(count - 1) for index in range(count)]


def structured_anchors(name, args):
    x_low = args.x_min + args.label_safe_margin_m + args.object_radius_m + args.reserve_m
    x_high = args.x_max - args.label_safe_margin_m - args.object_radius_m - args.reserve_m
    y_low = args.y_min + args.label_safe_margin_m + args.object_radius_m + args.reserve_m
    y_high = args.y_max - args.label_safe_margin_m - args.object_radius_m - args.reserve_m
    if x_low >= x_high or y_low >= y_high:
        raise ValueError("structured-layout reserve leaves no usable workspace")
    xs4 = _linspace(x_low, x_high, 4)
    xs3 = _linspace(x_low + 0.04, x_high - 0.04, 3)
    xs2 = _linspace(x_low + 0.07, x_high - 0.07, 2)
    y_top = y_high
    y_middle = y_low + 0.58 * (y_high - y_low)
    y_bottom = y_low + 0.16 * (y_high - y_low)
    if name == "two_rows":
        return [(x, y_top) for x in xs4] + [(x, y_bottom) for x in xs3]
    if name == "staggered":
        return (
            [(x, y_top) for x in xs3]
            + [(x, y_middle) for x in xs2]
            + [(x, y_bottom) for x in xs2]
        )
    if name == "columns":
        left, center, right = xs3
        return [
            (left, y_top), (left, y_middle), (left, y_bottom),
            (center, y_top), (center, y_bottom),
            (right, y_top), (right, y_middle),
        ]
    if name == "depth_bands":
        return [
            (xs3[0], y_top), (xs3[1], y_top), (xs3[2], y_top),
            (xs4[0], y_middle), (xs4[3], y_middle),
            (xs3[0], y_bottom), (xs3[2], y_bottom),
        ]
    raise ValueError("unknown structured layout family: {}".format(name))


def _distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _assignment_score(objects, objective, start_xy, primary_id):
    by_id = {str(item["candidate_id"]): item for item in objects}
    primary = by_id[str(primary_id)]
    others = [item for item in objects if str(item["candidate_id"]) != str(primary_id)]
    nearest = min(_distance(primary["xy"], item["xy"]) for item in others)
    movement = sum(float(item["assignment_displacement_m"]) ** 2 for item in objects)
    bread_angle = _angle_deg(start_xy, by_id["30"]["xy"], by_id["35"]["xy"])
    if objective == "natural":
        return movement
    if objective == "primary_dense":
        return nearest + 0.35 * movement
    if objective == "primary_isolated":
        return -nearest + 0.35 * movement
    if objective == "bread_close":
        return bread_angle + 8.0 * movement
    if objective == "bread_separated":
        return -bread_angle + 8.0 * movement
    raise ValueError("unknown assignment objective: {}".format(objective))


def assign_objects(template, anchors, objective, start_xy, args):
    best = None
    best_score = float("inf")
    for permutation in itertools.permutations(anchors):
        objects = []
        valid_displacement = True
        for item, xy in zip(template, permutation):
            displacement = _distance(item["xy"], xy)
            if args.max_displacement_m > 0.0 and displacement > args.max_displacement_m:
                valid_displacement = False
                break
            objects.append(dict(item, xy=xy, assignment_displacement_m=displacement))
        if not valid_displacement:
            continue
        if not _valid(objects, start_xy, args, reference=template):
            continue
        if not _is_label_safe(objects, args):
            continue
        score = _assignment_score(objects, objective, start_xy, args.primary_target_id)
        if score < best_score:
            best = objects
            best_score = score
    if best is None:
        raise RuntimeError(
            "no feasible assignment for family={} objective={}; relax max displacement or reserve"
            .format(args.current_family, objective)
        )
    return best, best_score


def _draw(path, objects, start_xy, args, title):
    import matplotlib.pyplot as plt
    from matplotlib import patches

    figure, axis = plt.subplots(figsize=(7.5, 7.0))
    axis.add_patch(patches.Rectangle(
        (args.x_min, args.y_min),
        args.x_max - args.x_min,
        args.y_max - args.y_min,
        fill=False,
        linestyle="--",
        edgecolor="#666666",
    ))
    axis.add_patch(patches.Circle(
        start_xy,
        args.plate_radius_m,
        facecolor="#EEEEEE",
        edgecolor="#222222",
        alpha=0.9,
    ))
    axis.plot(start_xy[0], start_xy[1], marker="*", color="black", markersize=12)
    colors = plt.get_cmap("tab10")
    for index, item in enumerate(objects):
        axis.add_patch(patches.Circle(
            item["xy"],
            item["radius_m"],
            facecolor=colors(index % 10),
            edgecolor="#333333",
            alpha=0.75,
        ))
        axis.text(item["xy"][0], item["xy"][1], item["object_name"], ha="center", va="center", fontsize=9)
    axis.set_title(title)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-layout", required=True)
    parser.add_argument("--input-layout-key", default="auto")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--primary-target-id", default="30")
    parser.add_argument("--density-radius-m", type=float, default=0.18)
    parser.add_argument("--x-min", type=float, default=0.25)
    parser.add_argument("--x-max", type=float, default=0.85)
    parser.add_argument("--y-min", type=float, default=-0.30)
    parser.add_argument("--y-max", type=float, default=0.30)
    parser.add_argument("--label-safe-margin-m", type=float, default=0.05)
    parser.add_argument("--reserve-m", type=float, default=0.015)
    parser.add_argument("--plate-radius-m", type=float, default=0.075)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.055)
    parser.add_argument("--max-pick-distance-m", type=float, default=0.65)
    parser.add_argument("--max-displacement-m", type=float, default=0.35)
    parser.add_argument("--start-x", type=float)
    parser.add_argument("--start-y", type=float)
    parser.add_argument("--start-region-radius-m", type=float, default=0.075)
    parser.add_argument("--start-samples-per-ring", type=int, default=8)
    parser.add_argument("--start-sample-rings", type=int, default=2)
    parser.add_argument("--corridor-radius-m", type=float, default=0.015)
    parser.add_argument("--early-path-fraction", type=float, default=0.45)
    parser.add_argument("--prompt-image-count", type=int, default=6)
    parser.add_argument("--early-observation-displacement-m", type=float, default=0.025)
    parser.add_argument("--trajectory-position-noise-m", type=float, default=0.008)
    parser.add_argument("--direction-confidence-sigma", type=float, default=2.0)
    parser.add_argument("--direction-competitor-angle-deg", type=float, default=20.0)
    parser.add_argument("--vlm-latency-sec", type=float, default=2.5)
    parser.add_argument("--assumed-user-speed-mps", type=float, default=0.06)
    parser.add_argument("--semantic-map-size-px", type=int, default=512)
    parser.add_argument("--semantic-workspace-x-min", type=float, default=0.20)
    parser.add_argument("--semantic-workspace-x-max", type=float, default=0.90)
    parser.add_argument("--semantic-workspace-y-min", type=float, default=-0.40)
    parser.add_argument("--semantic-workspace-y-max", type=float, default=0.45)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.expanduser(args.input_layout), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    _key, template = _layout_objects(raw, args.input_layout_key, args.object_radius_m)
    if len(template) != 7:
        raise ValueError("structured sandwich calibration requires exactly seven objects")
    start_xy, start_source = _resolve_start(raw, args)
    feature_args = _feature_args(args)
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    manifest_rows = []
    for index, (condition_name, family, objective) in enumerate(CONDITIONS, 1):
        args.current_family = family
        anchors = structured_anchors(family, args)
        objects, assignment_score = assign_objects(
            template, anchors, objective, start_xy, args
        )
        condition_id = "casper_structured_{:02d}_{}".format(index, condition_name)
        layout = _as_layout(condition_id, start_xy, args.plate_radius_m, objects)
        features = extract_features(layout, feature_args)
        design = _design_features(
            features, objects, args.primary_target_id, args.density_radius_m
        )
        layout.update({
            "version": "casper_structured_calibration_layout_v1",
            "method": "constrained_structured_experiment_design",
            "family": family,
            "assignment_objective": objective,
            "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
            "start_source": start_source,
            "design_features": design,
        })
        stem = "layout_{:02d}".format(index)
        layout_path = os.path.join(output_dir, stem + ".json")
        feature_path = os.path.join(output_dir, stem + "_features.json")
        image_path = os.path.join(output_dir, stem + ".png")
        with open(layout_path, "w", encoding="utf-8") as handle:
            json.dump(layout, handle, indent=2, sort_keys=True)
            handle.write("\n")
        with open(feature_path, "w", encoding="utf-8") as handle:
            json.dump(features, handle, indent=2, sort_keys=True)
            handle.write("\n")
        _draw(image_path, objects, start_xy, args, condition_name.replace("_", " ").title())
        manifest_rows.append({
            "condition_id": condition_id,
            "family": family,
            "assignment_objective": objective,
            "assignment_score": assignment_score,
            "layout_json": layout_path,
            "feature_json": feature_path,
            "image": image_path,
            "primary_neighbor_count": design["primary_neighbor_count"],
            "primary_robust_angle_p05_deg": design["primary_robust_angle_p05_deg"],
            "primary_crossing_probability": design["primary_crossing_probability"],
            "primary_required_observation_displacement_m": design[
                "primary_required_observation_displacement_m"
            ],
            "bread_pair_start_angle_deg": design["bread_pair_start_angle_deg"],
        })
    manifest = {
        "version": "casper_structured_calibration_design_v1",
        "method": "constrained_structured_experiment_design",
        "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
        "primary_target_id": str(args.primary_target_id),
        "reserve_m": float(args.reserve_m),
        "layouts": manifest_rows,
        "warning": "These are calibration conditions, not optimized layouts.",
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
