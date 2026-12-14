#!/usr/bin/env python3
"""Generate a diverse, physically feasible CASPER calibration layout set.

This is an experiment-design utility, not a layout optimizer. It samples local
mutations around a measured baseline and uses farthest-point selection in a
standardized feature space to cover different early-evidence failure modes.
"""

import argparse
import csv
import json
import math
import os
import random
import sys

from extract_casper_layout_features import _layout_objects, _resolve_start, extract_features
from generate_casper_pilot_layout import (
    _as_layout,
    _draw,
    _early_surrogate,
    _feature_args,
    _sample_local,
    _valid,
)


FEATURE_KEYS = (
    "nominal_crossing_count_total",
    "mean_start_crossing_probability",
    "worst_goal_early_direction_snr_p05",
    "mean_goal_early_direction_snr_p05",
    "worst_goal_progress_advantage_snr_p05",
    "mean_goal_progress_advantage_snr_p05",
    "mean_early_angular_competitor_count",
    "target_distance_spread_m",
    "worst_robust_corridor_clearance_m",
    "bread_pair_start_angle_deg",
    "mean_target_distance_m",
    "primary_neighbor_count",
    "primary_nearest_surface_clearance_m",
    "primary_robust_angle_p05_deg",
    "primary_direction_snr_p05",
    "primary_progress_advantage_snr_p05",
    "primary_angular_competitor_count",
    "primary_crossing_probability",
    "primary_target_nearest_probability",
    "primary_required_observation_displacement_m",
)


def _label_safe_bounds(args):
    margin = max(0.0, float(args.label_safe_margin_m))
    return {
        "x_min": float(args.x_min) + margin,
        "x_max": float(args.x_max) - margin,
        "y_min": float(args.y_min) + margin,
        "y_max": float(args.y_max) - margin,
    }


def _is_label_safe(objects, args):
    bounds = _label_safe_bounds(args)
    for item in objects:
        x, y = item["xy"]
        radius = float(item["radius_m"])
        if not (bounds["x_min"] + radius <= x <= bounds["x_max"] - radius):
            return False
        if not (bounds["y_min"] + radius <= y <= bounds["y_max"] - radius):
            return False
    return True


def _sample_feasible_seed(template, start_xy, rng, args, attempts=10000):
    """Create a valid walk seed when the measured baseline violates constraints."""
    safe = _label_safe_bounds(args)
    for _attempt in range(int(attempts)):
        sampled = []
        order = list(template)
        rng.shuffle(order)
        failed = False
        for reference in order:
            radius = float(reference["radius_m"])
            x_low = safe["x_min"] + radius
            x_high = safe["x_max"] - radius
            y_low = safe["y_min"] + radius
            y_high = safe["y_max"] - radius
            if args.max_displacement_m > 0.0:
                x_low = max(x_low, reference["xy"][0] - args.max_displacement_m)
                x_high = min(x_high, reference["xy"][0] + args.max_displacement_m)
                y_low = max(y_low, reference["xy"][1] - args.max_displacement_m)
                y_high = min(y_high, reference["xy"][1] + args.max_displacement_m)
            if x_low > x_high or y_low > y_high:
                failed = True
                break

            placed = None
            for _placement_attempt in range(200):
                candidate = (rng.uniform(x_low, x_high), rng.uniform(y_low, y_high))
                plate_required = args.plate_radius_m + radius + args.plate_clearance_m
                if math.hypot(candidate[0] - start_xy[0], candidate[1] - start_xy[1]) < plate_required:
                    continue
                if math.hypot(candidate[0] - start_xy[0], candidate[1] - start_xy[1]) > args.max_pick_distance_m:
                    continue
                if any(
                    math.hypot(candidate[0] - item["xy"][0], candidate[1] - item["xy"][1])
                    < radius + float(item["radius_m"]) + args.min_surface_clearance_m
                    for item in sampled
                ):
                    continue
                placed = dict(reference, xy=candidate)
                break
            if placed is None:
                failed = True
                break
            sampled.append(placed)
        if failed:
            continue
        sampled.sort(
            key=lambda item: (
                int(item["candidate_id"])
                if str(item["candidate_id"]).isdigit() else 10**9,
                str(item["candidate_id"]),
            )
        )
        if (
            _valid(sampled, start_xy, args, reference=template)
            and _is_label_safe(sampled, args)
        ):
            return sampled
    raise RuntimeError(
        "could not construct a feasible label-safe seed; relax displacement, "
        "clearance, or label-safe bounds"
    )


def _primary_goal(features, candidate_id):
    return next(
        (
            row for row in features.get("per_goal", [])
            if str(row.get("candidate_id")) == str(candidate_id)
        ),
        None,
    )


def _design_features(features, objects, primary_target_id, density_radius_m):
    values = dict(features["aggregate"])
    primary = _primary_goal(features, primary_target_id)
    if primary is None:
        raise ValueError(
            "primary target {} is not present in layout".format(primary_target_id)
        )
    primary_object = next(
        item for item in objects
        if str(item["candidate_id"]) == str(primary_target_id)
    )
    px, py = primary_object["xy"]
    neighbors = []
    for item in objects:
        if str(item["candidate_id"]) == str(primary_target_id):
            continue
        center_distance = math.hypot(item["xy"][0] - px, item["xy"][1] - py)
        surface_clearance = (
            center_distance
            - float(primary_object["radius_m"])
            - float(item["radius_m"])
        )
        neighbors.append((center_distance, surface_clearance))
    values.update({
        "primary_neighbor_count": sum(
            distance <= float(density_radius_m) for distance, _clearance in neighbors
        ),
        "primary_nearest_surface_clearance_m": min(
            (clearance for _distance, clearance in neighbors),
            default=0.0,
        ),
        "primary_robust_angle_p05_deg": primary.get("robust_angle_p05_deg"),
        "primary_direction_snr_p05": primary.get("robust_early_direction_snr_p05"),
        "primary_progress_advantage_snr_p05": primary.get(
            "robust_progress_advantage_snr_p05"
        ),
        "primary_angular_competitor_count": primary.get(
            "early_angular_competitor_count"
        ),
        "primary_crossing_probability": primary.get(
            "start_sample_crossing_probability"
        ),
        "primary_target_nearest_probability": primary.get(
            "start_sample_target_nearest_probability"
        ),
        "primary_required_observation_displacement_m": primary.get(
            "robust_required_observation_displacement_m"
        ),
    })
    return values


def _vector(candidate):
    values = candidate["design_features"]
    return [float(values.get(key) or 0.0) for key in FEATURE_KEYS]


def _standardize(vectors):
    means = []
    scales = []
    for column in zip(*vectors):
        mean = sum(column) / float(len(column))
        variance = sum((value - mean) ** 2 for value in column) / float(len(column))
        means.append(mean)
        scales.append(max(math.sqrt(variance), 1e-9))
    normalized = [
        [(value - means[index]) / scales[index] for index, value in enumerate(vector)]
        for vector in vectors
    ]
    return normalized, means, scales


def _feature_distance(first, second):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def _layout_rms(first, second):
    by_id = {item["candidate_id"]: item for item in second}
    squared = []
    for item in first:
        other = by_id[item["candidate_id"]]
        squared.append(
            (float(item["xy"][0]) - float(other["xy"][0])) ** 2
            + (float(item["xy"][1]) - float(other["xy"][1])) ** 2
        )
    return math.sqrt(sum(squared) / float(len(squared)))


def select_diverse(candidates, count, min_layout_rms_m):
    vectors, means, scales = _standardize([_vector(item) for item in candidates])
    baseline_vector = vectors[0]
    eligible = list(range(1, len(candidates)))
    selected = []
    while eligible and len(selected) < count:
        def score(index):
            references = [baseline_vector] + [vectors[value] for value in selected]
            return min(_feature_distance(vectors[index], reference) for reference in references)

        eligible.sort(key=score, reverse=True)
        chosen = None
        for index in eligible:
            if all(
                _layout_rms(candidates[index]["objects"], candidates[value]["objects"])
                >= min_layout_rms_m
                for value in selected
            ):
                chosen = index
                break
        if chosen is None:
            break
        selected.append(chosen)
        eligible.remove(chosen)
    return selected, means, scales


def _coverage_summary(candidates, selected_indices):
    output = {}
    for key in FEATURE_KEYS:
        pool = [float(item["design_features"].get(key) or 0.0) for item in candidates[1:]]
        selected = [
            float(candidates[index]["design_features"].get(key) or 0.0)
            for index in selected_indices
        ]
        output[key] = {
            "pool_min": min(pool),
            "pool_max": max(pool),
            "selected_min": min(selected),
            "selected_max": max(selected),
            "selected_span_fraction": (
                (max(selected) - min(selected)) / (max(pool) - min(pool))
                if max(pool) - min(pool) > 1e-12 else 1.0
            ),
        }
    return output


def _write_manifest_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-layout", required=True)
    parser.add_argument("--input-layout-key", default="auto")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--candidate-pool", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=6201)
    parser.add_argument("--start-x", type=float)
    parser.add_argument("--start-y", type=float)
    parser.add_argument("--x-min", type=float, default=0.25)
    parser.add_argument("--x-max", type=float, default=0.85)
    parser.add_argument("--y-min", type=float, default=-0.30)
    parser.add_argument("--y-max", type=float, default=0.30)
    parser.add_argument(
        "--label-safe-margin-m",
        type=float,
        default=0.05,
        help=(
            "Additional inset from the manual-labeler BEV boundary, beyond each "
            "object radius. Candidates outside this inset are rejected before "
            "surrogate evaluation."
        ),
    )
    parser.add_argument("--plate-radius-m", type=float, default=0.075)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.055)
    parser.add_argument("--min-pick-distance-m", type=float, default=0.19)
    parser.add_argument("--max-pick-distance-m", type=float, default=0.65)
    parser.add_argument("--max-displacement-m", type=float, default=0.20)
    parser.add_argument("--min-layout-rms-m", type=float, default=0.045)
    parser.add_argument(
        "--primary-target-id",
        default="30",
        help="First-stage target whose local ambiguity must be covered explicitly.",
    )
    parser.add_argument(
        "--density-radius-m",
        type=float,
        default=0.18,
        help="Center-distance radius used to count neighbors around the primary target.",
    )
    parser.add_argument("--local-sigma-start-m", type=float, default=0.08)
    parser.add_argument("--local-sigma-end-m", type=float, default=0.02)
    parser.add_argument("--restart-probability", type=float, default=0.20)
    parser.add_argument("--swap-probability", type=float, default=0.12)
    parser.add_argument("--target-robust-corridor-m", type=float, default=0.02)
    parser.add_argument("--target-robust-angle-deg", type=float, default=10.0)
    parser.add_argument("--target-bread-angle-deg", type=float, default=30.0)
    parser.add_argument("--target-early-direction-snr", type=float, default=0.8)
    parser.add_argument("--target-progress-advantage-snr", type=float, default=0.08)
    parser.add_argument("--target-required-observation-displacement-m", type=float, default=0.075)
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
    if args.count < 1 or args.candidate_pool <= args.count:
        raise ValueError("--candidate-pool must be larger than a positive --count")
    if args.density_radius_m <= 0.0:
        raise ValueError("--density-radius-m must be positive")
    with open(os.path.expanduser(args.input_layout), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    _, template = _layout_objects(raw, args.input_layout_key, args.object_radius_m)
    start_xy, start_source = _resolve_start(raw, args)
    feature_args = _feature_args(args)
    baseline_layout = _as_layout("casper_calibration_baseline", start_xy, args.plate_radius_m, template)
    baseline_features = extract_features(baseline_layout, feature_args)
    candidates = [{
        "objects": [dict(item, xy=tuple(item["xy"])) for item in template],
        "features": baseline_features,
        "design_features": _design_features(
            baseline_features,
            template,
            args.primary_target_id,
            args.density_radius_m,
        ),
    }]
    rng = random.Random(args.seed)
    baseline_is_valid = (
        _valid(template, start_xy, args, reference=template)
        and _is_label_safe(template, args)
    )
    walk_template = (
        candidates[0]["objects"]
        if baseline_is_valid
        else _sample_feasible_seed(template, start_xy, rng, args)
    )
    current = walk_template
    attempts = max(int(args.candidate_pool) * 8, 100)
    rejection_counts = {"invalid_geometry": 0, "label_unsafe": 0}
    for attempt in range(attempts):
        progress = float(attempt % max(1, args.candidate_pool)) / float(max(1, args.candidate_pool - 1))
        proposal = _sample_local(walk_template, current, rng, args, progress)
        if not _valid(proposal, start_xy, args, reference=template):
            rejection_counts["invalid_geometry"] += 1
            continue
        if not _is_label_safe(proposal, args):
            rejection_counts["label_unsafe"] += 1
            continue
        current = proposal
        layout = _as_layout("candidate", start_xy, args.plate_radius_m, proposal)
        features = extract_features(layout, feature_args)
        candidates.append({
            "objects": proposal,
            "features": features,
            "design_features": _design_features(
                features,
                proposal,
                args.primary_target_id,
                args.density_radius_m,
            ),
        })
        if len(candidates) >= int(args.candidate_pool) + 1:
            break
    if len(candidates) <= int(args.count):
        raise RuntimeError(
            "not enough valid candidates for requested calibration set: "
            "valid={} requested={} attempts={} rejections={}".format(
                len(candidates) - 1,
                args.count,
                attempts,
                rejection_counts,
            )
        )

    selected, means, scales = select_diverse(candidates, int(args.count), float(args.min_layout_rms_m))
    if len(selected) < int(args.count):
        raise RuntimeError("could not select enough physically distinct calibration layouts")

    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    manifest_rows = []
    for output_index, candidate_index in enumerate(selected, 1):
        candidate = candidates[candidate_index]
        condition_id = "casper_calibration_{:02d}".format(output_index)
        layout = _as_layout(condition_id, start_xy, args.plate_radius_m, candidate["objects"])
        surrogate = _early_surrogate(candidate["features"], args)
        layout.update({
            "version": "casper_calibration_layout_v1",
            "method": "diversity_calibration_design",
            "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
            "start_source": start_source,
            "feature_space": list(FEATURE_KEYS),
            "early_evidence_surrogate": surrogate,
            "label_safe_bounds": _label_safe_bounds(args),
            "label_safe_margin_m": float(args.label_safe_margin_m),
        })
        stem = "layout_{:02d}".format(output_index)
        layout_path = os.path.join(output_dir, stem + ".json")
        feature_path = os.path.join(output_dir, stem + "_features.json")
        image_path = os.path.join(output_dir, stem + ".png")
        with open(layout_path, "w", encoding="utf-8") as handle:
            json.dump(layout, handle, indent=2, sort_keys=True)
            handle.write("\n")
        with open(feature_path, "w", encoding="utf-8") as handle:
            json.dump(candidate["features"], handle, indent=2, sort_keys=True)
            handle.write("\n")
        _draw(
            image_path,
            template,
            candidate["objects"],
            start_xy,
            args,
            candidates[0]["features"],
            candidate["features"],
            optimized_title="CASPER calibration layout {:02d}".format(output_index),
        )
        design_features = candidate["design_features"]
        row = {
            "condition_id": condition_id,
            "layout_json": layout_path,
            "feature_json": feature_path,
            "image": image_path,
            "worst_early_risk": surrogate["worst_goal_risk"],
            "mean_early_risk": surrogate["mean_goal_risk"],
        }
        for key in FEATURE_KEYS:
            row[key] = design_features.get(key)
        manifest_rows.append(row)

    manifest = {
        "version": "casper_calibration_design_v1",
        "method": "farthest_point_standardized_feature_space",
        "seed": int(args.seed),
        "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
        "candidate_pool_requested": int(args.candidate_pool),
        "candidate_pool_valid": len(candidates) - 1,
        "baseline_satisfies_generation_constraints": baseline_is_valid,
        "feasible_seed_repaired": not baseline_is_valid,
        "proposal_rejection_counts": rejection_counts,
        "selected_count": len(selected),
        "feature_keys": list(FEATURE_KEYS),
        "feature_means": means,
        "feature_scales": scales,
        "primary_target_id": str(args.primary_target_id),
        "density_radius_m": float(args.density_radius_m),
        "feature_coverage": _coverage_summary(candidates, selected),
        "min_layout_rms_m": float(args.min_layout_rms_m),
        "label_safe_bounds": _label_safe_bounds(args),
        "label_safe_margin_m": float(args.label_safe_margin_m),
        "layouts": manifest_rows,
        "warning": (
            "Calibration layouts span feature space; they are not predicted-optimal "
            "layouts. Physical testing still requires a camera-view preflight."
        ),
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _write_manifest_csv(os.path.join(output_dir, "manifest.csv"), manifest_rows)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
