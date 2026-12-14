#!/usr/bin/env python3
"""Generate a lightweight geometry-only CASPER pilot layout.

This is deliberately not the final learned CASPER surrogate optimizer. It uses
small baseline-seeded local mutations and lexicographic ranking of the
interpretable features produced by extract_casper_layout_features.py. It does
not impose a fan, circle, row, or other layout topology.
"""

import argparse
import json
import math
import os
import random
import sys
from types import SimpleNamespace

from extract_casper_layout_features import _layout_objects, _resolve_start, extract_features


def _distance(first, second):
    return math.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))


def _feature_args(args):
    return SimpleNamespace(
        layout_key="objects",
        start_x=args.start_x,
        start_y=args.start_y,
        start_region_radius_m=args.start_region_radius_m,
        start_samples_per_ring=args.start_samples_per_ring,
        start_sample_rings=args.start_sample_rings,
        object_radius_m=args.object_radius_m,
        corridor_radius_m=args.corridor_radius_m,
        early_path_fraction=args.early_path_fraction,
        prompt_image_count=args.prompt_image_count,
        early_observation_displacement_m=args.early_observation_displacement_m,
        trajectory_position_noise_m=args.trajectory_position_noise_m,
        direction_confidence_sigma=args.direction_confidence_sigma,
        direction_competitor_angle_deg=args.direction_competitor_angle_deg,
        vlm_latency_sec=args.vlm_latency_sec,
        assumed_user_speed_mps=args.assumed_user_speed_mps,
        semantic_map_size_px=args.semantic_map_size_px,
        semantic_workspace_x_min=args.semantic_workspace_x_min,
        semantic_workspace_x_max=args.semantic_workspace_x_max,
        semantic_workspace_y_min=args.semantic_workspace_y_min,
        semantic_workspace_y_max=args.semantic_workspace_y_max,
    )


def _as_layout(condition_id, start_xy, plate_radius_m, objects):
    return {
        "condition_id": condition_id,
        "coordinate_frame": "base",
        "plate_xy": list(start_xy),
        "plate_radius_m": float(plate_radius_m),
        "objects": [
            {
                "candidate_id": item["candidate_id"],
                "object_name": item["object_name"],
                "radius_m": item["radius_m"],
                "position": {"x": item["xy"][0], "y": item["xy"][1], "z": 0.0},
            }
            for item in objects
        ],
    }


def _valid(objects, start_xy, args, reference=None):
    for item in objects:
        x, y = item["xy"]
        radius = float(item["radius_m"])
        if not (args.x_min + radius <= x <= args.x_max - radius):
            return False
        if not (args.y_min + radius <= y <= args.y_max - radius):
            return False
        if _distance(item["xy"], start_xy) > args.max_pick_distance_m:
            return False
        if reference is not None and args.max_displacement_m > 0.0:
            reference_item = next(
                value for value in reference
                if value["candidate_id"] == item["candidate_id"]
            )
            if _distance(item["xy"], reference_item["xy"]) > args.max_displacement_m:
                return False
        required = args.plate_radius_m + radius + args.plate_clearance_m
        if _distance(item["xy"], start_xy) < required:
            return False
    for index, first in enumerate(objects):
        for second in objects[index + 1:]:
            required = (
                float(first["radius_m"])
                + float(second["radius_m"])
                + args.min_surface_clearance_m
            )
            if _distance(first["xy"], second["xy"]) < required:
                return False
    return True


def _sample_local(template, best, rng, args, progress):
    source = template if rng.random() < args.restart_probability else best
    sampled = [dict(item, xy=tuple(item["xy"])) for item in source]
    sigma = (
        float(args.local_sigma_start_m) * (1.0 - progress)
        + float(args.local_sigma_end_m) * progress
    )
    if rng.random() < args.swap_probability:
        first, second = rng.sample(range(len(sampled)), 2)
        sampled[first]["xy"], sampled[second]["xy"] = sampled[second]["xy"], sampled[first]["xy"]
    else:
        move_count = 1 if rng.random() < 0.75 else min(2, len(sampled))
        for index in rng.sample(range(len(sampled)), move_count):
            radius = float(sampled[index]["radius_m"])
            x = float(sampled[index]["xy"][0]) + rng.gauss(0.0, sigma)
            y = float(sampled[index]["xy"][1]) + rng.gauss(0.0, sigma)
            sampled[index]["xy"] = (
                max(args.x_min + radius, min(args.x_max - radius, x)),
                max(args.y_min + radius, min(args.y_max - radius, y)),
            )
    return sampled


def _early_surrogate(features, args):
    per_goal = []
    for item in features["per_goal"]:
        required_displacement = item.get("robust_required_observation_displacement_m")
        direction_shortfall = max(
            0.0,
            float(args.target_early_direction_snr)
            - float(item["robust_early_direction_snr_p05"]),
        ) / max(float(args.target_early_direction_snr), 1e-9)
        progress_shortfall = max(
            0.0,
            float(args.target_progress_advantage_snr)
            - float(item["robust_progress_advantage_snr_p05"]),
        ) / max(float(args.target_progress_advantage_snr), 1e-9)
        displacement_excess = (
            max(
                0.0,
                float(required_displacement)
                - float(args.target_required_observation_displacement_m),
            )
            / max(float(args.target_required_observation_displacement_m), 1e-9)
            if required_displacement is not None
            else 1.0
        )
        risk = (
            0.50 * direction_shortfall
            + 0.30 * progress_shortfall
            + 0.20 * min(displacement_excess, 4.0)
        )
        per_goal.append(
            {
                "candidate_id": item["candidate_id"],
                "object_name": item["object_name"],
                "risk": risk,
                "direction_shortfall": direction_shortfall,
                "progress_shortfall": progress_shortfall,
                "required_displacement_excess": displacement_excess,
            }
        )
    risks = [item["risk"] for item in per_goal]
    return {
        "model": "uncalibrated_early_evidence_v1",
        "worst_goal_risk": max(risks),
        "mean_goal_risk": sum(risks) / float(len(risks)),
        "per_goal": per_goal,
    }


def _rank(features, args):
    aggregate = features["aggregate"]
    early_surrogate = _early_surrogate(features, args)
    corridor_shortfall = max(
        0.0,
        float(args.target_robust_corridor_m)
        - float(aggregate["worst_robust_corridor_clearance_m"]),
    )
    angle_shortfall = max(
        0.0,
        float(args.target_robust_angle_deg)
        - float(aggregate["worst_robust_min_angle_deg"]),
    )
    bread_shortfall = max(
        0.0,
        float(args.target_bread_angle_deg)
        - float(aggregate.get("bread_pair_start_angle_deg") or 0.0),
    )
    # Early evidence comes first because physical CASPER must decide from a
    # short, noisy trajectory. Full-path geometry remains a constraint and
    # tie-breaker; it cannot hide a goal with weak early evidence.
    return (
        round(float(early_surrogate["worst_goal_risk"]), 9),
        round(float(early_surrogate["mean_goal_risk"]), 9),
        int(aggregate["nominal_crossing_count_total"]),
        round(float(aggregate["mean_start_crossing_probability"]), 9),
        round(float(aggregate["mean_early_crossing_probability"]), 9),
        round(corridor_shortfall, 9),
        round(angle_shortfall, 9),
        round(bread_shortfall, 9),
        round(float(aggregate["mean_target_distance_m"]), 9),
        -round(float(aggregate["worst_robust_corridor_clearance_m"]), 9),
        -round(float(aggregate["worst_robust_min_angle_deg"]), 9),
    )


def _draw(
    path,
    initial,
    optimized,
    start_xy,
    args,
    initial_features,
    optimized_features,
    optimized_title="CASPER geometry pilot",
):
    import matplotlib.pyplot as plt
    from matplotlib import patches

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for axis, objects, title, features in (
        (axes[0], initial, "Input layout", initial_features),
        (axes[1], optimized, optimized_title, optimized_features),
    ):
        axis.add_patch(
            patches.Rectangle(
                (args.x_min, args.y_min),
                args.x_max - args.x_min,
                args.y_max - args.y_min,
                fill=False,
                linestyle="--",
                edgecolor="#555555",
            )
        )
        axis.add_patch(
            patches.Circle(start_xy, args.start_region_radius_m, fill=False, linestyle=":", edgecolor="red")
        )
        axis.plot(start_xy[0], start_xy[1], marker="*", color="black", markersize=12, label="plate/start")
        colors = plt.get_cmap("tab10")
        for index, item in enumerate(objects):
            x, y = item["xy"]
            axis.plot([start_xy[0], x], [start_xy[1], y], color="#bbbbbb", linewidth=0.7, zorder=0)
            axis.add_patch(
                patches.Circle((x, y), item["radius_m"], facecolor=colors(index), alpha=0.72, edgecolor="#333333")
            )
            axis.text(x, y, item["object_name"], ha="center", va="center", fontsize=8)
        aggregate = features["aggregate"]
        axis.set_title(
            "{}\ncrossings={}  robust angle={:.1f} deg  robust corridor={:.3f} m".format(
                title,
                aggregate["nominal_crossing_count_total"],
                aggregate["worst_robust_min_angle_deg"],
                aggregate["worst_robust_corridor_clearance_m"],
            )
        )
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        axis.grid(alpha=0.2)
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-layout", required=True)
    parser.add_argument("--input-layout-key", default="auto")
    parser.add_argument("--output-layout", required=True)
    parser.add_argument("--output-image", default="")
    parser.add_argument("--condition-id", default="casper_geometry_pilot")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--start-x", type=float)
    parser.add_argument("--start-y", type=float)
    parser.add_argument("--x-min", type=float, default=0.25)
    parser.add_argument("--x-max", type=float, default=0.85)
    parser.add_argument("--y-min", type=float, default=-0.32)
    parser.add_argument("--y-max", type=float, default=0.40)
    parser.add_argument("--plate-radius-m", type=float, default=0.075)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.055)
    parser.add_argument("--min-pick-distance-m", type=float, default=0.19)
    parser.add_argument("--max-pick-distance-m", type=float, default=0.65)
    parser.add_argument("--max-displacement-m", type=float, default=0.20)
    parser.add_argument("--local-sigma-start-m", type=float, default=0.06)
    parser.add_argument("--local-sigma-end-m", type=float, default=0.01)
    parser.add_argument("--restart-probability", type=float, default=0.08)
    parser.add_argument("--swap-probability", type=float, default=0.08)
    parser.add_argument("--target-robust-corridor-m", type=float, default=0.02)
    parser.add_argument("--target-robust-angle-deg", type=float, default=10.0)
    parser.add_argument("--target-bread-angle-deg", type=float, default=30.0)
    parser.add_argument("--target-early-direction-snr", type=float, default=0.8)
    parser.add_argument("--target-progress-advantage-snr", type=float, default=0.08)
    parser.add_argument(
        "--target-required-observation-displacement-m", type=float, default=0.075
    )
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
    _, template = _layout_objects(raw, args.input_layout_key, args.object_radius_m)
    start_xy, start_source = _resolve_start(raw, args)
    feature_args = _feature_args(args)
    initial_layout = _as_layout("input", start_xy, args.plate_radius_m, template)
    initial_features = extract_features(initial_layout, feature_args)

    rng = random.Random(args.seed)
    if not _valid(template, start_xy, args, reference=template):
        raise RuntimeError("input baseline violates configured physical constraints")
    best_objects = [dict(item, xy=tuple(item["xy"])) for item in template]
    best_features = initial_features
    best_rank = _rank(initial_features, args)
    valid_samples = 1
    accepted_improvements = 0
    sample_count = max(1, int(args.samples))
    for sample_index in range(sample_count):
        progress = float(sample_index) / float(max(1, sample_count - 1))
        candidate = _sample_local(template, best_objects, rng, args, progress)
        if not _valid(candidate, start_xy, args, reference=template):
            continue
        valid_samples += 1
        layout = _as_layout(args.condition_id, start_xy, args.plate_radius_m, candidate)
        features = extract_features(layout, feature_args)
        rank = _rank(features, args)
        if rank < best_rank:
            best_objects = candidate
            best_features = features
            best_rank = rank
            accepted_improvements += 1

    output = _as_layout(args.condition_id, start_xy, args.plate_radius_m, best_objects)
    output.update(
        {
            "version": "casper_geometry_pilot_v2",
            "method": "baseline_seeded_local_mutation_lexicographic",
            "seed": int(args.seed),
            "requested_samples": int(args.samples),
            "valid_samples": int(valid_samples),
            "accepted_improvements": int(accepted_improvements),
            "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
            "source_layout_key": args.input_layout_key,
            "start_source": start_source,
            "bounds": {"x": [args.x_min, args.x_max], "y": [args.y_min, args.y_max]},
            "constraints": {
                "plate_clearance_m": args.plate_clearance_m,
                "min_surface_clearance_m": args.min_surface_clearance_m,
                "min_pick_distance_m": args.min_pick_distance_m,
                "max_pick_distance_m": args.max_pick_distance_m,
                "max_displacement_m": args.max_displacement_m,
                "target_robust_corridor_m": args.target_robust_corridor_m,
                "target_robust_angle_deg": args.target_robust_angle_deg,
                "target_bread_angle_deg": args.target_bread_angle_deg,
                "target_early_direction_snr": args.target_early_direction_snr,
                "target_progress_advantage_snr": args.target_progress_advantage_snr,
                "target_required_observation_displacement_m": (
                    args.target_required_observation_displacement_m
                ),
            },
            "ranking": [
                "minimize_worst_goal_early_evidence_risk",
                "minimize_mean_goal_early_evidence_risk",
                "nominal_crossing_count_total",
                "mean_start_crossing_probability",
                "mean_early_crossing_probability",
                "robust_corridor_shortfall",
                "robust_angle_shortfall",
                "bread_pair_angle_shortfall",
                "mean_target_distance",
                "maximize_residual_robust_corridor",
                "maximize_residual_robust_angle",
            ],
            "initial_geometry_features": initial_features["aggregate"],
            "initial_early_evidence_surrogate": _early_surrogate(initial_features, args),
            "geometry_features": best_features,
            "early_evidence_surrogate": _early_surrogate(best_features, args),
        }
    )
    output_path = os.path.abspath(os.path.expanduser(args.output_layout))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.output_image:
        _draw(
            os.path.expanduser(args.output_image),
            template,
            best_objects,
            start_xy,
            args,
            initial_features,
            best_features,
        )
    print(
        json.dumps(
            {
                "output_layout": output_path,
                "output_image": os.path.abspath(os.path.expanduser(args.output_image)) if args.output_image else "",
                "valid_samples": valid_samples,
                "accepted_improvements": accepted_improvements,
                "initial": initial_features["aggregate"],
                "pilot": best_features["aggregate"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
