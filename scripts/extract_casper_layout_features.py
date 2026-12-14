#!/usr/bin/env python3
"""Extract lightweight geometry features for CASPER-oriented layout search.

The extractor makes no VLM calls and does not optimize a layout. It evaluates
how distinguishable straight-line approaches to each target are from a plate
start region. The resulting features are intended for later calibration
against physical CASPER prediction logs.
"""

import argparse
import csv
import json
import math
import os
import sys


PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _xy(value):
    if isinstance(value, dict):
        if isinstance(value.get("position"), dict):
            value = value["position"]
        if "xy" in value:
            return _xy(value["xy"])
        x = _number(value.get("x"))
        y = _number(value.get("y"))
        return (x, y) if x is not None and y is not None else None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x = _number(value[0])
        y = _number(value[1])
        return (x, y) if x is not None and y is not None else None
    return None


def _distance(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _percentile(values, quantile):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    index = int(math.ceil(float(quantile) * len(values))) - 1
    return values[max(0, min(index, len(values) - 1))]


def _angle_deg(origin, first, second):
    ax = float(first[0]) - float(origin[0])
    ay = float(first[1]) - float(origin[1])
    bx = float(second[0]) - float(origin[0])
    by = float(second[1]) - float(origin[1])
    an = math.hypot(ax, ay)
    bn = math.hypot(bx, by)
    if an < 1e-9 or bn < 1e-9:
        return 0.0
    cosine = max(-1.0, min(1.0, (ax * bx + ay * by) / (an * bn)))
    return math.degrees(math.acos(cosine))


def _point_segment_distance(point, start, end):
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return _distance(point, start), 0.0, 0.0
    raw_t = (
        (float(point[0]) - float(start[0])) * dx
        + (float(point[1]) - float(start[1])) * dy
    ) / denom
    t = max(0.0, min(1.0, raw_t))
    closest = (float(start[0]) + t * dx, float(start[1]) + t * dy)
    return _distance(point, closest), t, raw_t


def _start_samples(center, radius_m, samples_per_ring, rings):
    samples = [tuple(center)]
    if radius_m <= 0.0 or samples_per_ring <= 0 or rings <= 0:
        return samples
    for ring in range(1, rings + 1):
        radius = float(radius_m) * float(ring) / float(rings)
        offset = (ring % 2) * math.pi / float(samples_per_ring)
        for index in range(samples_per_ring):
            angle = offset + 2.0 * math.pi * float(index) / float(samples_per_ring)
            samples.append(
                (
                    float(center[0]) + radius * math.cos(angle),
                    float(center[1]) + radius * math.sin(angle),
                )
            )
    return samples


def _layout_objects(raw, layout_key, default_radius_m):
    selected_key = layout_key
    if layout_key == "auto":
        if isinstance(raw.get("objects"), list):
            selected_key = "objects"
        elif isinstance(raw.get("optimized_positions"), dict):
            selected_key = "optimized_positions"
        elif isinstance(raw.get("initial_positions"), dict):
            selected_key = "initial_positions"
        else:
            raise ValueError("layout has no objects, optimized_positions, or initial_positions")

    radius_by_id = {}
    candidate_ids = [str(value) for value in raw.get("candidate_ids") or []]
    for candidate_id, radius in zip(candidate_ids, raw.get("radii_m") or []):
        numeric = _number(radius)
        if numeric is not None:
            radius_by_id[candidate_id] = numeric

    objects = []
    source = raw.get(selected_key)
    if selected_key == "objects":
        if not isinstance(source, list):
            raise ValueError("objects must be a list")
        entries = [(str(item.get("candidate_id") or ""), item) for item in source]
    else:
        if not isinstance(source, dict):
            raise ValueError("{} must be an object".format(selected_key))
        entries = [(str(candidate_id), item) for candidate_id, item in source.items()]

    for candidate_id, item in entries:
        if not candidate_id or not isinstance(item, dict):
            continue
        position = _xy(item)
        if position is None:
            continue
        radius = _number(
            item.get("radius_m"),
            _number(item.get("observed_radius_m"), radius_by_id.get(candidate_id)),
        )
        objects.append(
            {
                "candidate_id": candidate_id,
                "object_name": str(item.get("object_name") or item.get("name") or candidate_id),
                "xy": position,
                "radius_m": float(radius if radius is not None else default_radius_m),
            }
        )
    if len(objects) < 2:
        raise ValueError("at least two positioned candidates are required")
    objects.sort(key=lambda item: (int(item["candidate_id"]) if item["candidate_id"].isdigit() else 10**9, item["candidate_id"]))
    return selected_key, objects


def _resolve_start(raw, args):
    if args.start_x is not None or args.start_y is not None:
        if args.start_x is None or args.start_y is None:
            raise ValueError("--start-x and --start-y must be provided together")
        return (float(args.start_x), float(args.start_y)), "cli"
    for key in ("plate_xy", "start_xy"):
        value = _xy(raw.get(key))
        if value is not None:
            return value, key
    return (0.51, -0.33), "default"


def _evaluate_start(start, target, objects, corridor_radius_m, early_fraction):
    target_xy = target["xy"]
    early_end = (
        float(start[0]) + early_fraction * (float(target_xy[0]) - float(start[0])),
        float(start[1]) + early_fraction * (float(target_xy[1]) - float(start[1])),
    )
    rows = []
    for distractor in objects:
        if distractor["candidate_id"] == target["candidate_id"]:
            continue
        angle = _angle_deg(start, target_xy, distractor["xy"])
        distance, segment_t, raw_t = _point_segment_distance(distractor["xy"], start, target_xy)
        early_distance, early_t, early_raw_t = _point_segment_distance(
            distractor["xy"], start, early_end
        )
        exclusion_radius = float(corridor_radius_m) + float(distractor["radius_m"])
        rows.append(
            {
                "candidate_id": distractor["candidate_id"],
                "object_name": distractor["object_name"],
                "angle_deg": angle,
                "corridor_clearance_m": distance - exclusion_radius,
                "corridor_segment_t": segment_t,
                "corridor_raw_t": raw_t,
                "early_corridor_clearance_m": early_distance - exclusion_radius,
                "early_corridor_segment_t": early_t,
                "early_corridor_raw_t": early_raw_t,
            }
        )
    by_angle = min(rows, key=lambda item: item["angle_deg"])
    by_corridor = min(rows, key=lambda item: item["corridor_clearance_m"])
    by_early = min(rows, key=lambda item: item["early_corridor_clearance_m"])
    return {
        "min_angle_deg": by_angle["angle_deg"],
        "angle_distractor_id": by_angle["candidate_id"],
        "angle_distractor_name": by_angle["object_name"],
        "min_corridor_clearance_m": by_corridor["corridor_clearance_m"],
        "corridor_distractor_id": by_corridor["candidate_id"],
        "corridor_distractor_name": by_corridor["object_name"],
        "crossing_ids": [item["candidate_id"] for item in rows if item["corridor_clearance_m"] <= 0.0],
        "min_early_corridor_clearance_m": by_early["early_corridor_clearance_m"],
        "early_corridor_distractor_id": by_early["candidate_id"],
        "early_corridor_distractor_name": by_early["object_name"],
        "early_crossing_ids": [
            item["candidate_id"] for item in rows if item["early_corridor_clearance_m"] <= 0.0
        ],
    }


def _early_evidence(start, target, objects, args, min_angle_deg):
    target_distance = _distance(start, target["xy"])
    if target_distance < 1e-9:
        direction = (0.0, 0.0)
    else:
        direction = (
            (float(target["xy"][0]) - float(start[0])) / target_distance,
            (float(target["xy"][1]) - float(start[1])) / target_distance,
        )
    observed_displacement = min(
        target_distance,
        max(0.0, float(args.early_observation_displacement_m)),
    )
    observed_endpoint = (
        float(start[0]) + observed_displacement * direction[0],
        float(start[1]) + observed_displacement * direction[1],
    )
    delayed_displacement = min(
        target_distance,
        observed_displacement
        + max(0.0, float(args.assumed_user_speed_mps))
        * max(0.0, float(args.vlm_latency_sec)),
    )
    delayed_endpoint = (
        float(start[0]) + delayed_displacement * direction[0],
        float(start[1]) + delayed_displacement * direction[1],
    )

    observed_distances = sorted(
        (
            _distance(observed_endpoint, item["xy"]),
            item["candidate_id"],
            item["object_name"],
        )
        for item in objects
    )
    delayed_distances = sorted(
        (
            _distance(delayed_endpoint, item["xy"]),
            item["candidate_id"],
            item["object_name"],
        )
        for item in objects
    )
    target_id = target["candidate_id"]
    observed_rank = next(
        index + 1 for index, item in enumerate(observed_distances)
        if item[1] == target_id
    )
    delayed_rank = next(
        index + 1 for index, item in enumerate(delayed_distances)
        if item[1] == target_id
    )
    observed_target_distance = next(item[0] for item in observed_distances if item[1] == target_id)
    delayed_target_distance = next(item[0] for item in delayed_distances if item[1] == target_id)
    observed_nearest_distractor = next(item for item in observed_distances if item[1] != target_id)
    delayed_nearest_distractor = next(item for item in delayed_distances if item[1] != target_id)

    progress_rows = []
    for item in objects:
        start_distance = _distance(start, item["xy"])
        observed_distance = _distance(observed_endpoint, item["xy"])
        progress_rows.append(
            (
                start_distance - observed_distance,
                item["candidate_id"],
                item["object_name"],
            )
        )
    target_progress = next(item[0] for item in progress_rows if item[1] == target_id)
    strongest_distractor_progress = max(
        (item for item in progress_rows if item[1] != target_id),
        key=lambda item: item[0],
    )
    progress_advantage = target_progress - strongest_distractor_progress[0]
    progress_noise = math.sqrt(2.0) * max(
        0.0, float(args.trajectory_position_noise_m)
    )

    direction_noise_deg = math.degrees(
        math.atan2(
            math.sqrt(2.0) * max(0.0, float(args.trajectory_position_noise_m)),
            max(observed_displacement, 1e-9),
        )
    )
    direction_snr = float(min_angle_deg) / max(direction_noise_deg, 1e-9)
    required_displacement = None
    required_angle = float(min_angle_deg) / max(float(args.direction_confidence_sigma), 1e-9)
    if required_angle > 1e-6:
        tangent = math.tan(math.radians(min(89.0, required_angle)))
        if tangent > 1e-9:
            required_displacement = (
                math.sqrt(2.0) * max(0.0, float(args.trajectory_position_noise_m))
                / tangent
            )

    x_span = max(1e-9, float(args.semantic_workspace_x_max) - float(args.semantic_workspace_x_min))
    y_span = max(1e-9, float(args.semantic_workspace_y_max) - float(args.semantic_workspace_y_min))
    observed_pixel_displacement = math.hypot(
        observed_displacement * direction[0] / x_span * float(args.semantic_map_size_px),
        observed_displacement * direction[1] / y_span * float(args.semantic_map_size_px),
    )
    angular_competitors = sum(
        1
        for item in objects
        if item["candidate_id"] != target_id
        and _angle_deg(start, target["xy"], item["xy"])
        <= float(args.direction_competitor_angle_deg)
    )
    return {
        "observed_displacement_m": observed_displacement,
        "observed_pixel_displacement": observed_pixel_displacement,
        "observation_fraction_of_target_distance": (
            observed_displacement / target_distance if target_distance > 1e-9 else 1.0
        ),
        "observed_target_rank": observed_rank,
        "observed_target_is_nearest": observed_rank == 1,
        "observed_target_distance_m": observed_target_distance,
        "observed_nearest_distractor_id": observed_nearest_distractor[1],
        "observed_nearest_distractor_name": observed_nearest_distractor[2],
        "observed_distance_margin_m": observed_nearest_distractor[0] - observed_target_distance,
        "target_progress_m": target_progress,
        "strongest_distractor_progress_id": strongest_distractor_progress[1],
        "strongest_distractor_progress_name": strongest_distractor_progress[2],
        "progress_advantage_m": progress_advantage,
        "progress_advantage_snr": progress_advantage / max(progress_noise, 1e-9),
        "direction_noise_deg": direction_noise_deg,
        "direction_snr": direction_snr,
        "required_observation_displacement_m": required_displacement,
        "direction_evidence_sufficient": (
            required_displacement is not None
            and observed_displacement >= required_displacement
        ),
        "angular_competitor_count": angular_competitors,
        "delayed_displacement_m": delayed_displacement,
        "latency_travel_m": max(0.0, delayed_displacement - observed_displacement),
        "latency_travel_fraction_of_target_distance": (
            max(0.0, delayed_displacement - observed_displacement) / target_distance
            if target_distance > 1e-9 else 0.0
        ),
        "delayed_target_rank": delayed_rank,
        "delayed_target_distance_m": delayed_target_distance,
        "delayed_nearest_distractor_id": delayed_nearest_distractor[1],
        "delayed_nearest_distractor_name": delayed_nearest_distractor[2],
        "delayed_distance_margin_m": delayed_nearest_distractor[0] - delayed_target_distance,
    }


def extract_features(raw, args):
    layout_key, objects = _layout_objects(raw, args.layout_key, args.object_radius_m)
    start_xy, start_source = _resolve_start(raw, args)
    samples = _start_samples(
        start_xy,
        args.start_region_radius_m,
        args.start_samples_per_ring,
        args.start_sample_rings,
    )

    per_goal = []
    for target in objects:
        evaluations = [
            _evaluate_start(
                start,
                target,
                objects,
                args.corridor_radius_m,
                args.early_path_fraction,
            )
            for start in samples
        ]
        early_evidence = [
            _early_evidence(
                start,
                target,
                objects,
                args,
                evaluation["min_angle_deg"],
            )
            for start, evaluation in zip(samples, evaluations)
        ]
        nominal = evaluations[0]
        nominal_early = early_evidence[0]
        angles = [item["min_angle_deg"] for item in evaluations]
        corridors = [item["min_corridor_clearance_m"] for item in evaluations]
        early_corridors = [item["min_early_corridor_clearance_m"] for item in evaluations]
        crossing_counts = [len(item["crossing_ids"]) for item in evaluations]
        early_crossing_counts = [len(item["early_crossing_ids"]) for item in evaluations]
        required_displacements = [
            item["required_observation_displacement_m"]
            for item in early_evidence
            if item["required_observation_displacement_m"] is not None
        ]

        surface_rows = []
        for distractor in objects:
            if distractor["candidate_id"] == target["candidate_id"]:
                continue
            surface_rows.append(
                (
                    _distance(target["xy"], distractor["xy"])
                    - float(target["radius_m"])
                    - float(distractor["radius_m"]),
                    distractor,
                )
            )
        nearest_surface, nearest_object = min(surface_rows, key=lambda item: item[0])
        per_goal.append(
            {
                "candidate_id": target["candidate_id"],
                "object_name": target["object_name"],
                "target_x_m": target["xy"][0],
                "target_y_m": target["xy"][1],
                "target_radius_m": target["radius_m"],
                "target_distance_from_start_m": _distance(start_xy, target["xy"]),
                "nominal_min_angle_deg": nominal["min_angle_deg"],
                "nominal_angle_distractor_id": nominal["angle_distractor_id"],
                "nominal_angle_distractor_name": nominal["angle_distractor_name"],
                "robust_min_angle_deg": min(angles),
                "robust_angle_p05_deg": _percentile(angles, 0.05),
                "nominal_min_corridor_clearance_m": nominal["min_corridor_clearance_m"],
                "nominal_corridor_distractor_id": nominal["corridor_distractor_id"],
                "nominal_corridor_distractor_name": nominal["corridor_distractor_name"],
                "robust_min_corridor_clearance_m": min(corridors),
                "robust_corridor_p05_m": _percentile(corridors, 0.05),
                "nominal_crossing_count": len(nominal["crossing_ids"]),
                "nominal_crossing_ids": nominal["crossing_ids"],
                "start_sample_crossing_probability": sum(value > 0 for value in crossing_counts) / float(len(crossing_counts)),
                "worst_start_crossing_count": max(crossing_counts),
                "nominal_min_early_corridor_clearance_m": nominal["min_early_corridor_clearance_m"],
                "nominal_early_corridor_distractor_id": nominal["early_corridor_distractor_id"],
                "nominal_early_corridor_distractor_name": nominal["early_corridor_distractor_name"],
                "robust_min_early_corridor_clearance_m": min(early_corridors),
                "early_crossing_probability": sum(value > 0 for value in early_crossing_counts) / float(len(early_crossing_counts)),
                "nearest_object_surface_clearance_m": nearest_surface,
                "nearest_object_id": nearest_object["candidate_id"],
                "nearest_object_name": nearest_object["object_name"],
                "early_observed_displacement_m": nominal_early["observed_displacement_m"],
                "early_observed_pixel_displacement": nominal_early["observed_pixel_displacement"],
                "early_observation_fraction_of_target_distance": nominal_early["observation_fraction_of_target_distance"],
                "early_target_rank": nominal_early["observed_target_rank"],
                "early_target_is_nearest": nominal_early["observed_target_is_nearest"],
                "early_nearest_distractor_id": nominal_early["observed_nearest_distractor_id"],
                "early_nearest_distractor_name": nominal_early["observed_nearest_distractor_name"],
                "early_distance_margin_m": nominal_early["observed_distance_margin_m"],
                "robust_min_early_distance_margin_m": min(
                    item["observed_distance_margin_m"] for item in early_evidence
                ),
                "early_target_progress_m": nominal_early["target_progress_m"],
                "early_strongest_distractor_progress_id": nominal_early[
                    "strongest_distractor_progress_id"
                ],
                "early_strongest_distractor_progress_name": nominal_early[
                    "strongest_distractor_progress_name"
                ],
                "early_progress_advantage_m": nominal_early["progress_advantage_m"],
                "early_progress_advantage_snr": nominal_early["progress_advantage_snr"],
                "robust_progress_advantage_p05_m": _percentile(
                    [item["progress_advantage_m"] for item in early_evidence], 0.05
                ),
                "robust_progress_advantage_snr_p05": _percentile(
                    [item["progress_advantage_snr"] for item in early_evidence], 0.05
                ),
                "start_sample_target_nearest_probability": sum(
                    bool(item["observed_target_is_nearest"]) for item in early_evidence
                ) / float(len(early_evidence)),
                "early_direction_noise_deg": nominal_early["direction_noise_deg"],
                "early_direction_snr": nominal_early["direction_snr"],
                "robust_min_early_direction_snr": min(
                    item["direction_snr"] for item in early_evidence
                ),
                "robust_early_direction_snr_p05": _percentile(
                    [item["direction_snr"] for item in early_evidence], 0.05
                ),
                "mean_early_direction_snr": sum(
                    item["direction_snr"] for item in early_evidence
                ) / float(len(early_evidence)),
                "required_observation_displacement_m": nominal_early["required_observation_displacement_m"],
                "robust_required_observation_displacement_m": (
                    max(required_displacements) if required_displacements else None
                ),
                "start_sample_direction_sufficient_probability": sum(
                    bool(item["direction_evidence_sufficient"]) for item in early_evidence
                ) / float(len(early_evidence)),
                "early_angular_competitor_count": nominal_early["angular_competitor_count"],
                "latency_travel_m": nominal_early["latency_travel_m"],
                "latency_travel_fraction_of_target_distance": nominal_early["latency_travel_fraction_of_target_distance"],
                "delayed_target_rank": nominal_early["delayed_target_rank"],
                "delayed_nearest_distractor_id": nominal_early["delayed_nearest_distractor_id"],
                "delayed_nearest_distractor_name": nominal_early["delayed_nearest_distractor_name"],
                "delayed_distance_margin_m": nominal_early["delayed_distance_margin_m"],
            }
        )

    pair_features = []
    for first_index, first in enumerate(objects):
        for second in objects[first_index + 1:]:
            pair_features.append(
                {
                    "candidate_ids": [first["candidate_id"], second["candidate_id"]],
                    "object_names": [first["object_name"], second["object_name"]],
                    "center_distance_m": _distance(first["xy"], second["xy"]),
                    "surface_clearance_m": (
                        _distance(first["xy"], second["xy"])
                        - float(first["radius_m"])
                        - float(second["radius_m"])
                    ),
                    "start_angle_deg": _angle_deg(start_xy, first["xy"], second["xy"]),
                    "visual_similarity_group": (
                        "bread"
                        if {first["object_name"], second["object_name"]}
                        == {"bread_bottom", "bread_top"}
                        else ""
                    ),
                }
            )

    bread_pair = next(
        (item for item in pair_features if item["visual_similarity_group"] == "bread"),
        None,
    )
    robust_required = [
        item["robust_required_observation_displacement_m"]
        for item in per_goal
        if item["robust_required_observation_displacement_m"] is not None
    ]
    aggregate = {
        "candidate_count": len(objects),
        "start_sample_count": len(samples),
        "mean_target_distance_m": sum(item["target_distance_from_start_m"] for item in per_goal) / len(per_goal),
        "max_target_distance_m": max(item["target_distance_from_start_m"] for item in per_goal),
        "target_distance_spread_m": (
            max(item["target_distance_from_start_m"] for item in per_goal)
            - min(item["target_distance_from_start_m"] for item in per_goal)
        ),
        "worst_nominal_min_angle_deg": min(item["nominal_min_angle_deg"] for item in per_goal),
        "worst_robust_min_angle_deg": min(item["robust_min_angle_deg"] for item in per_goal),
        "worst_nominal_corridor_clearance_m": min(item["nominal_min_corridor_clearance_m"] for item in per_goal),
        "worst_robust_corridor_clearance_m": min(item["robust_min_corridor_clearance_m"] for item in per_goal),
        "nominal_crossing_count_total": sum(item["nominal_crossing_count"] for item in per_goal),
        "mean_start_crossing_probability": sum(item["start_sample_crossing_probability"] for item in per_goal) / len(per_goal),
        "mean_early_crossing_probability": sum(item["early_crossing_probability"] for item in per_goal) / len(per_goal),
        "min_object_surface_clearance_m": min(item["surface_clearance_m"] for item in pair_features),
        "bread_pair_start_angle_deg": bread_pair["start_angle_deg"] if bread_pair else None,
        "bread_pair_surface_clearance_m": bread_pair["surface_clearance_m"] if bread_pair else None,
        "prompt_image_count": int(args.prompt_image_count),
        "worst_early_direction_snr": min(item["robust_min_early_direction_snr"] for item in per_goal),
        "worst_goal_early_direction_snr_p05": min(
            item["robust_early_direction_snr_p05"] for item in per_goal
        ),
        "mean_goal_early_direction_snr_p05": sum(
            item["robust_early_direction_snr_p05"] for item in per_goal
        ) / float(len(per_goal)),
        "worst_goal_progress_advantage_snr_p05": min(
            item["robust_progress_advantage_snr_p05"] for item in per_goal
        ),
        "mean_goal_progress_advantage_snr_p05": sum(
            item["robust_progress_advantage_snr_p05"] for item in per_goal
        ) / float(len(per_goal)),
        "max_required_observation_displacement_m": max(robust_required) if robust_required else None,
        "mean_start_sample_direction_sufficient_probability": sum(
            item["start_sample_direction_sufficient_probability"] for item in per_goal
        ) / len(per_goal),
        "mean_early_target_nearest_probability": sum(
            item["start_sample_target_nearest_probability"] for item in per_goal
        ) / len(per_goal),
        "worst_early_distance_margin_m": min(
            item["robust_min_early_distance_margin_m"] for item in per_goal
        ),
        "mean_early_angular_competitor_count": sum(
            item["early_angular_competitor_count"] for item in per_goal
        ) / float(len(per_goal)),
        "min_early_observed_pixel_displacement": min(
            item["early_observed_pixel_displacement"] for item in per_goal
        ),
        "mean_latency_travel_fraction_of_target_distance": sum(
            item["latency_travel_fraction_of_target_distance"] for item in per_goal
        ) / float(len(per_goal)),
    }
    return {
        "version": "casper_layout_features_v2",
        "condition_id": str(raw.get("condition_id") or ""),
        "source_layout_key": layout_key,
        "start_xy": list(start_xy),
        "start_source": start_source,
        "start_region_radius_m": float(args.start_region_radius_m),
        "corridor_radius_m": float(args.corridor_radius_m),
        "early_path_fraction": float(args.early_path_fraction),
        "early_evidence_model": {
            "observation_displacement_m": float(args.early_observation_displacement_m),
            "trajectory_position_noise_m": float(args.trajectory_position_noise_m),
            "direction_confidence_sigma": float(args.direction_confidence_sigma),
            "direction_competitor_angle_deg": float(args.direction_competitor_angle_deg),
            "vlm_latency_sec": float(args.vlm_latency_sec),
            "assumed_user_speed_mps": float(args.assumed_user_speed_mps),
            "semantic_map_size_px": int(args.semantic_map_size_px),
        },
        "aggregate": aggregate,
        "per_goal": per_goal,
        "pair_features": pair_features,
    }


def _write_csv(path, rows):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-json", required=True)
    parser.add_argument(
        "--layout-key",
        default="auto",
        choices=("auto", "objects", "initial_positions", "optimized_positions"),
    )
    parser.add_argument("--start-x", type=float)
    parser.add_argument("--start-y", type=float)
    parser.add_argument("--start-region-radius-m", type=float, default=0.075)
    parser.add_argument("--start-samples-per-ring", type=int, default=8)
    parser.add_argument("--start-sample-rings", type=int, default=2)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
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
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--per-goal-csv", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 < args.early_path_fraction <= 1.0:
        raise ValueError("--early-path-fraction must be in (0, 1]")
    with open(os.path.expanduser(args.layout_json), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    result = extract_features(raw, args)
    output_path = os.path.abspath(os.path.expanduser(args.output_json))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _write_csv(args.per_goal_csv, result["per_goal"])
    print(json.dumps({"output": output_path, "aggregate": result["aggregate"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
