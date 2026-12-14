#!/usr/bin/env python3
"""Optimize a CASPER layout with explainable geometry or a learned surrogate."""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict

import joblib
import numpy as np

from casper_offline_common import (
    PICK_IDS,
    candidate_choice_feature_dict,
    feature_dict,
    load_layout,
    read_jsonl,
    transplant_trajectory,
)


def distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def object_xy(item):
    return (float(item["position"]["x"]), float(item["position"]["y"]))


def copy_objects(objects):
    return [dict(item, position=dict(item["position"])) for item in objects]


def layout_rms_distance(first, second):
    """Return the RMS object displacement between two labeled layouts."""
    first_by_id = {item["candidate_id"]: object_xy(item) for item in first}
    second_by_id = {item["candidate_id"]: object_xy(item) for item in second}
    shared = sorted(set(first_by_id) & set(second_by_id))
    if not shared:
        return float("inf")
    squared = [distance(first_by_id[key], second_by_id[key]) ** 2 for key in shared]
    return math.sqrt(sum(squared) / float(len(squared)))


def diverse_shortlist(candidates, size, min_distance_m):
    """Keep the best candidates while avoiding near-duplicate layouts."""
    selected = []
    for candidate in sorted(candidates, key=lambda row: row["objective"]):
        if all(
            layout_rms_distance(candidate["objects"], existing["objects"]) >= min_distance_m
            for existing in selected
        ):
            selected.append(candidate)
            if len(selected) >= max(1, size):
                break
    return selected


def repair_bounds(objects, args):
    repaired = copy_objects(objects)
    robust_buffer = (
        args.robust_position_tolerance_m
        if getattr(args, "objective_mode", "surrogate") == "analytical"
        else 0.0
    )
    for item in repaired:
        radius = float(item.get("radius_m", args.object_radius_m))
        item["position"]["x"] = max(
            args.x_min + args.label_safe_margin_m + radius + robust_buffer,
            min(
                args.x_max - args.label_safe_margin_m - radius - robust_buffer,
                float(item["position"]["x"]),
            ),
        )
        item["position"]["y"] = max(
            args.y_min + args.label_safe_margin_m + radius + robust_buffer,
            min(
                args.y_max - args.label_safe_margin_m - radius - robust_buffer,
                float(item["position"]["y"]),
            ),
        )
    return repaired


def feasible(objects, start_xy, reference, args):
    reference_by_id = {item["candidate_id"]: object_xy(item) for item in reference}
    robust_buffer = (
        args.robust_position_tolerance_m
        if getattr(args, "objective_mode", "surrogate") == "analytical"
        else 0.0
    )
    for item in objects:
        radius = float(item.get("radius_m", args.object_radius_m))
        x_value, y_value = object_xy(item)
        if not (args.x_min + args.label_safe_margin_m + radius + robust_buffer <= x_value <= args.x_max - args.label_safe_margin_m - radius - robust_buffer):
            return False
        if not (args.y_min + args.label_safe_margin_m + radius + robust_buffer <= y_value <= args.y_max - args.label_safe_margin_m - radius - robust_buffer):
            return False
        if distance((x_value, y_value), start_xy) < args.plate_radius_m + radius + args.plate_clearance_m + robust_buffer:
            return False
        if args.max_displacement_m > 0 and distance((x_value, y_value), reference_by_id[item["candidate_id"]]) > args.max_displacement_m:
            return False
    for index, first in enumerate(objects):
        for second in objects[index + 1:]:
            required_surface_clearance = args.min_surface_clearance_m
            if getattr(args, "objective_mode", "surrogate") == "analytical":
                required_surface_clearance = max(
                    required_surface_clearance,
                    args.required_visual_clearance_m,
                )
            required = (
                float(first.get("radius_m", args.object_radius_m))
                + float(second.get("radius_m", args.object_radius_m))
                + required_surface_clearance
                + 2.0 * robust_buffer
            )
            if distance(object_xy(first), object_xy(second)) < required:
                return False
    return True


def proposal(source, reference, rng, args, restart_layouts=None):
    restart_layouts = restart_layouts or [reference]
    if rng.random() <= args.restart_probability:
        output = copy_objects(rng.choice(restart_layouts))
    else:
        output = copy_objects(source)
    count = 1 if rng.random() < 0.7 else 2
    robust_buffer = (
        args.robust_position_tolerance_m
        if getattr(args, "objective_mode", "surrogate") == "analytical"
        else 0.0
    )
    for item in rng.sample(output, min(count, len(output))):
        radius = float(item.get("radius_m", args.object_radius_m))
        x_value = float(item["position"]["x"]) + rng.gauss(0.0, args.mutation_sigma_m)
        y_value = float(item["position"]["y"]) + rng.gauss(0.0, args.mutation_sigma_m)
        item["position"]["x"] = max(
            args.x_min + args.label_safe_margin_m + radius + robust_buffer,
            min(args.x_max - args.label_safe_margin_m - radius - robust_buffer, x_value),
        )
        item["position"]["y"] = max(
            args.y_min + args.label_safe_margin_m + radius + robust_buffer,
            min(args.y_max - args.label_safe_margin_m - radius - robust_buffer, y_value),
        )
    return output


def snapshot_indices(length, count):
    if length < 2:
        return []
    count = max(1, min(count, length - 1))
    return sorted(set(max(1, int(round((index + 1) * (length - 1) / float(count)))) for index in range(count)))


def motion_progress_indices(history, progress_values):
    """Select the first sample reaching each cumulative XY-motion fraction."""
    if len(history) < 2:
        return []
    cumulative = [0.0]
    for first, second in zip(history, history[1:]):
        first_xy = object_xy({"position": first.get("ee_position") or {}})
        second_xy = object_xy({"position": second.get("ee_position") or {}})
        cumulative.append(cumulative[-1] + distance(first_xy, second_xy))
    total = cumulative[-1]
    if total < 1e-9:
        return []
    indices = []
    for progress in progress_values:
        threshold = float(progress) * total
        index = min(
            range(1, len(cumulative)),
            key=lambda candidate: abs(cumulative[candidate] - threshold),
        )
        indices.append(max(1, index))
    return sorted(set(indices))


def motion_progress_at_index(history, index):
    cumulative = [0.0]
    for first, second in zip(history, history[1:]):
        first_xy = object_xy({"position": first.get("ee_position") or {}})
        second_xy = object_xy({"position": second.get("ee_position") or {}})
        cumulative.append(cumulative[-1] + distance(first_xy, second_xy))
    if not cumulative or cumulative[-1] < 1e-9:
        return 0.0
    return cumulative[min(index, len(cumulative) - 1)] / cumulative[-1]


def early_response_metrics(episode_rows, candidate_probability_rows, candidate_ids):
    """Aggregate balanced early-intent metrics used by the surrogate objective."""
    target_probabilities = defaultdict(list)
    nonmonotonic_drops = []
    first_separable_by_target = defaultdict(list)
    wrong_after_evidence = []
    for episode in episode_rows:
        probabilities = list(episode.get("correct_probabilities") or [])
        target_probabilities[str(episode["target_candidate_id"])].extend(probabilities)
        nonmonotonic_drops.extend(
            max(0.0, previous - current)
            for previous, current in zip(probabilities, probabilities[1:])
        )
        margins = list(episode.get("choice_margins") or [])
        progress_values = list(episode.get("progress_values") or [])
        first_separable = next(
            (progress for progress, margin in zip(progress_values, margins) if margin >= 0.0),
            1.0,
        )
        first_separable_by_target[str(episode["target_candidate_id"])].append(first_separable)
        wrong_after_evidence.extend(
            wrong
            for progress, wrong in zip(
                progress_values,
                episode.get("wrong_choice_probabilities") or [],
            )
            if progress >= 0.30
        )
    target_means = {
        target_id: float(np.mean(values))
        for target_id, values in target_probabilities.items()
        if values
    }
    mean_correct = float(np.mean(list(target_means.values()))) if target_means else 0.0
    worst_correct = min(target_means.values()) if target_means else 0.0
    candidate_distribution = {}
    for candidate_id in candidate_ids:
        values = [float(row.get(candidate_id, 0.0)) for row in candidate_probability_rows]
        candidate_distribution[candidate_id] = float(np.mean(values)) if values else 0.0
    dominance = max(candidate_distribution.values()) if candidate_distribution else 0.0
    uniform = 1.0 / float(len(candidate_ids)) if candidate_ids else 0.0
    target_first_separable = {
        target_id: float(np.mean(values))
        for target_id, values in first_separable_by_target.items()
        if values
    }
    return {
        "surrogate_macro_correct_probability": mean_correct,
        "surrogate_worst_target_correct_probability": worst_correct,
        "surrogate_target_correct_probability": target_means,
        "surrogate_progress_nonmonotonicity": (
            float(np.mean(nonmonotonic_drops)) if nonmonotonic_drops else 0.0
        ),
        "surrogate_candidate_prediction_distribution": candidate_distribution,
        "surrogate_prediction_dominance": dominance,
        "surrogate_uniform_candidate_probability": uniform,
        "surrogate_prediction_dominance_excess": max(0.0, dominance - uniform),
        "surrogate_mean_first_separable_progress": (
            float(np.mean(list(target_first_separable.values())))
            if target_first_separable else 1.0
        ),
        "surrogate_worst_target_first_separable_progress": (
            max(target_first_separable.values()) if target_first_separable else 1.0
        ),
        "surrogate_target_first_separable_progress": target_first_separable,
        "surrogate_wrong_probability_after_evidence": (
            float(np.mean(wrong_after_evidence)) if wrong_after_evidence else 1.0
        ),
    }


def select_balanced_primitives(primitives, count):
    buckets = defaultdict(list)
    for primitive in primitives:
        buckets[str(primitive.get("target_candidate_id") or "unknown")].append(primitive)
    selected = []
    depth = 0
    keys = sorted(buckets)
    while len(selected) < max(1, count):
        added = False
        for key in keys:
            if depth < len(buckets[key]):
                selected.append(buckets[key][depth])
                added = True
                if len(selected) >= max(1, count):
                    break
        if not added:
            break
        depth += 1
    return selected


def primitives_by_target(primitives, count):
    buckets = defaultdict(list)
    for primitive in primitives:
        buckets[str(primitive.get("target_candidate_id") or "unknown")].append(primitive)
    return {
        target_id: rows[:max(1, count)]
        for target_id, rows in buckets.items()
    }


def corridor_metrics(objects, start_xy, args, extra_clearance_m=0.0):
    """Measure distractors intersecting straight approach corridors from start."""
    rows = []
    blocked_targets = set()
    for target in objects:
        target_xy = object_xy(target)
        dx = target_xy[0] - start_xy[0]
        dy = target_xy[1] - start_xy[1]
        denominator = dx * dx + dy * dy
        if denominator < 1e-12:
            continue
        for distractor in objects:
            if distractor["candidate_id"] == target["candidate_id"]:
                continue
            point = object_xy(distractor)
            projection = (
                (point[0] - start_xy[0]) * dx
                + (point[1] - start_xy[1]) * dy
            ) / denominator
            if not args.corridor_projection_min < projection < args.corridor_projection_max:
                continue
            nearest = (start_xy[0] + projection * dx, start_xy[1] + projection * dy)
            center_distance = distance(point, nearest)
            required = (
                float(distractor.get("radius_m", args.object_radius_m))
                + args.trajectory_corridor_radius_m
                + float(extra_clearance_m)
            )
            intrusion = max(0.0, required - center_distance)
            if intrusion > 0.0:
                blocked_targets.add(str(target["candidate_id"]))
                rows.append({
                    "target_candidate_id": str(target["candidate_id"]),
                    "blocker_candidate_id": str(distractor["candidate_id"]),
                    "projection": projection,
                    "center_distance_m": center_distance,
                    "required_clearance_m": required,
                    "intrusion_m": intrusion,
                })
    return {
        "corridor_crossing_count": len(rows),
        "corridor_blocked_target_count": len(blocked_targets),
        "corridor_total_intrusion_m": sum(row["intrusion_m"] for row in rows),
        "corridor_worst_intrusion_m": max((row["intrusion_m"] for row in rows), default=0.0),
        "corridor_crossings": rows,
    }


def trajectory_ambiguity_row(objects, target_id, history, args):
    positions = {str(item["candidate_id"]): object_xy(item) for item in objects}
    target_id = str(target_id)
    if target_id not in positions or not history:
        return None
    end_position = history[-1].get("ee_position") or history[-1]
    end_xy = (float(end_position["x"]), float(end_position["y"]))
    target_distance = distance(end_xy, positions[target_id])
    distractor_distances = [
        distance(end_xy, position)
        for candidate_id, position in positions.items()
        if candidate_id != target_id
    ]
    nearest_other = min(distractor_distances, default=target_distance)
    minimum_path_clearance = float("inf")
    for sample in history:
        position = sample.get("ee_position") or sample
        point = (float(position["x"]), float(position["y"]))
        for item in objects:
            if str(item["candidate_id"]) == target_id:
                continue
            center_clearance = distance(point, object_xy(item))
            required = float(item.get("radius_m", args.object_radius_m)) + args.trajectory_corridor_radius_m
            minimum_path_clearance = min(minimum_path_clearance, center_clearance - required)
    if not math.isfinite(minimum_path_clearance):
        minimum_path_clearance = 1.0
    margin = nearest_other - target_distance
    return {
        "endpoint_target_margin_m": margin,
        "endpoint_misleading": float(margin < 0.0),
        "path_clearance_m": minimum_path_clearance,
        "path_clearance_violation": float(minimum_path_clearance < 0.0),
    }


def class_probability(package, features):
    matrix = package["vectorizer"].transform([features])
    values = package["classifier"].predict_proba(matrix)[0]
    return dict(zip(package["classifier"].classes_, values)), max(0.0, float(package["latency_model"].predict(matrix)[0]))


def ood_metrics(package, matrix, args):
    detector = package.get("ood_detector")
    if detector is None:
        if args.disable_ood_constraint:
            return {
                "ood_available": False,
                "ood_constraint_passed": True,
                "ood_threshold": None,
                "ood_distance_mean": 0.0,
                "ood_distance_p95": 0.0,
                "ood_distance_max": 0.0,
                "ood_exceedance_rate": 0.0,
                "ood_tail_penalty": 0.0,
            }
        raise RuntimeError("surrogate has no OOD detector; retrain it or pass --disable-ood-constraint")
    standardized = detector["scaler"].transform(matrix)
    distances = np.sqrt(np.maximum(0.0, detector["model"].mahalanobis(standardized)))
    threshold = float(args.ood_threshold if args.ood_threshold > 0.0 else detector["threshold"])
    ratios = distances / max(threshold, 1e-9)
    exceedance_rate = float(np.mean(distances > threshold))
    distance_mean = float(np.mean(distances))
    distance_p95 = float(np.quantile(distances, 0.95))
    distance_max = float(np.max(distances))
    reference = getattr(args, "ood_reference", None)
    if reference:
        allowed_exceedance = min(
            args.max_ood_exceedance_rate,
            reference["ood_exceedance_rate"] + args.ood_reference_exceedance_tolerance,
        )
        allowed_mean = reference["ood_distance_mean"] * args.ood_reference_distance_ratio
        allowed_p95 = reference["ood_distance_p95"] * args.ood_reference_distance_ratio
        allowed_max = reference["ood_distance_max"] * args.ood_reference_distance_ratio
    else:
        allowed_exceedance = min(
            args.max_ood_exceedance_rate,
            exceedance_rate + args.ood_reference_exceedance_tolerance,
        )
        allowed_mean = distance_mean * args.ood_reference_distance_ratio
        allowed_p95 = distance_p95 * args.ood_reference_distance_ratio
        allowed_max = distance_max * args.ood_reference_distance_ratio
    passed = bool(
        exceedance_rate <= allowed_exceedance
        and distance_mean <= allowed_mean
        and distance_p95 <= allowed_p95
        and distance_max <= allowed_max
    )
    return {
        "ood_available": True,
        "ood_constraint_passed": passed,
        "ood_threshold": threshold,
        "ood_distance_mean": distance_mean,
        "ood_distance_p95": distance_p95,
        "ood_distance_max": distance_max,
        "ood_exceedance_rate": exceedance_rate,
        "ood_tail_penalty": float(np.mean(np.maximum(0.0, ratios - 1.0) ** 2)),
        "ood_allowed_exceedance_rate": allowed_exceedance,
        "ood_allowed_distance_mean": allowed_mean,
        "ood_allowed_distance_p95": allowed_p95,
        "ood_allowed_distance_max": allowed_max,
    }


def robust_start_points(start_xy, radius_m, count):
    """Return deterministic plate/start samples for repeatable robust scoring."""
    points = [tuple(start_xy)]
    if radius_m <= 0.0 or count <= 1:
        return points
    for index in range(count - 1):
        angle = 2.0 * math.pi * index / float(count - 1)
        points.append((
            start_xy[0] + radius_m * math.cos(angle),
            start_xy[1] + radius_m * math.sin(angle),
        ))
    return points


def angle_degrees(origin, first, second):
    first_vector = (first[0] - origin[0], first[1] - origin[1])
    second_vector = (second[0] - origin[0], second[1] - origin[1])
    denominator = math.hypot(*first_vector) * math.hypot(*second_vector)
    if denominator < 1e-12:
        return 0.0
    cosine = (
        first_vector[0] * second_vector[0]
        + first_vector[1] * second_vector[1]
    ) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def candidate_motion_score(start, endpoint, candidate, corridor_intrusion_m, args):
    """Return an explainable trajectory-conditioned score for one candidate."""
    motion = (endpoint[0] - start[0], endpoint[1] - start[1])
    motion_length = math.hypot(*motion)
    candidate_vector = (candidate[0] - endpoint[0], candidate[1] - endpoint[1])
    candidate_distance = math.hypot(*candidate_vector)
    initial_distance = distance(start, candidate)

    if motion_length < 1e-12 or candidate_distance < 1e-12:
        alignment = 0.0 if motion_length < 1e-12 else 1.0
    else:
        alignment = (
            motion[0] * candidate_vector[0] + motion[1] * candidate_vector[1]
        ) / (motion_length * candidate_distance)
        alignment = max(-1.0, min(1.0, alignment))

    progress = (initial_distance - candidate_distance) / max(initial_distance, 1e-9)
    progress = max(-1.0, min(1.0, progress))
    displacement_gate = min(
        1.0,
        motion_length / max(getattr(args, "score_displacement_gate_m", 0.05), 1e-9),
    )
    endpoint_proximity = -candidate_distance / max(
        getattr(args, "score_endpoint_scale_m", 0.50),
        1e-9,
    )
    corridor_penalty = corridor_intrusion_m / max(
        getattr(args, "endpoint_margin_scale_m", 0.10),
        1e-9,
    )
    terms = {
        "alignment": alignment,
        "progress": progress,
        "gated_endpoint_proximity": displacement_gate * endpoint_proximity,
        "corridor_penalty": corridor_penalty,
    }
    score = (
        getattr(args, "score_alignment_weight", 0.55) * terms["alignment"]
        + getattr(args, "score_progress_weight", 0.30) * terms["progress"]
        + getattr(args, "score_endpoint_weight", 0.15) * terms["gated_endpoint_proximity"]
        - getattr(args, "score_corridor_weight", 0.10) * terms["corridor_penalty"]
    )
    return score, terms


def task_stages(candidate_ids, target_sequence):
    """Return (target, active candidates) stages with completed targets removed."""
    candidate_ids = [str(candidate_id) for candidate_id in candidate_ids]
    sequence = [str(candidate_id) for candidate_id in target_sequence]
    if not sequence:
        return [(target_id, list(candidate_ids)) for target_id in candidate_ids]

    unknown = [target_id for target_id in sequence if target_id not in candidate_ids]
    if unknown:
        raise ValueError("target sequence contains unknown candidate ids: {}".format(",".join(unknown)))
    if len(sequence) != len(set(sequence)):
        raise ValueError("target sequence cannot contain duplicate candidate ids")

    active = list(candidate_ids)
    stages = []
    for target_id in sequence:
        stages.append((target_id, list(active)))
        active.remove(target_id)
    return stages


def candidate_probabilities(scores):
    """Convert candidate utilities to a numerically stable categorical belief."""
    if not scores:
        return {}
    maximum = max(scores.values())
    exponentials = {
        candidate_id: math.exp(value - maximum)
        for candidate_id, value in scores.items()
    }
    total = sum(exponentials.values())
    return {
        candidate_id: value / total
        for candidate_id, value in exponentials.items()
    }


def normalized_entropy(probability_by_id):
    if len(probability_by_id) <= 1:
        return 0.0
    entropy = -sum(
        probability * math.log(max(probability, 1e-12))
        for probability in probability_by_id.values()
    )
    return entropy / math.log(len(probability_by_id))


def evaluate_analytical(objects, start_xy, args):
    """Score geometry that is directly observable by CASPER's visual-motion prompt."""
    positions = {str(item["candidate_id"]): object_xy(item) for item in objects}
    radii = {
        str(item["candidate_id"]): float(item.get("radius_m", args.object_radius_m))
        for item in objects
    }
    candidate_ids = sorted(positions, key=int)
    stages = task_stages(candidate_ids, getattr(args, "target_sequence", []))
    objects_by_id = {str(item["candidate_id"]): item for item in objects}
    starts = robust_start_points(
        start_xy,
        args.robust_start_radius_m,
        args.robust_start_samples,
    )
    placement_buffer = 2.0 * args.robust_position_tolerance_m

    visual_clearances = []
    for index, first_id in enumerate(candidate_ids):
        for second_id in candidate_ids[index + 1:]:
            visual_clearances.append(
                distance(positions[first_id], positions[second_id])
                - radii[first_id]
                - radii[second_id]
                - placement_buffer
            )

    angles = []
    endpoint_margins = []
    score_margins = []
    target_probabilities = []
    prediction_entropies = []
    first_separable = []
    target_angle_minima = defaultdict(list)
    target_endpoint_margins = defaultdict(list)
    target_score_margins = defaultdict(list)
    target_probabilities_by_id = defaultdict(list)
    target_entropies = defaultdict(list)
    target_first_separable = defaultdict(list)
    travel_distances = []
    corridor_rows = []
    for robust_start in starts:
        for target_id, active_ids in stages:
            distractor_ids = [candidate_id for candidate_id in active_ids if candidate_id != target_id]
            for distractor_id in active_ids:
                if distractor_id == target_id:
                    continue
                value = angle_degrees(
                    robust_start,
                    positions[target_id],
                    positions[distractor_id],
                )
                angles.append(value)
                target_angle_minima[target_id].append(value)

            active_objects = [objects_by_id[candidate_id] for candidate_id in active_ids]
            active_corridor = corridor_metrics(
                active_objects,
                robust_start,
                args,
                extra_clearance_m=args.robust_position_tolerance_m,
            )
            target_crossings = [
                row for row in active_corridor["corridor_crossings"]
                if str(row["target_candidate_id"]) == target_id
            ]
            corridor_rows.append({
                "corridor_crossing_count": len(target_crossings),
                "corridor_total_intrusion_m": sum(row["intrusion_m"] for row in target_crossings),
                "corridor_worst_intrusion_m": max(
                    (row["intrusion_m"] for row in target_crossings),
                    default=0.0,
                ),
                "corridor_crossings": target_crossings,
            })
            corridor_intrusion_by_target = defaultdict(float)
            for crossing in active_corridor["corridor_crossings"]:
                corridor_intrusion_by_target[str(crossing["target_candidate_id"])] += float(
                    crossing["intrusion_m"]
                )

            target = positions[target_id]
            travel_distances.append(distance(robust_start, target))
            dx = target[0] - robust_start[0]
            dy = target[1] - robust_start[1]
            separable_progress = 1.0
            found = False
            for progress in args.early_progress_values:
                endpoint = (
                    robust_start[0] + progress * dx,
                    robust_start[1] + progress * dy,
                )
                target_distance = distance(endpoint, target)
                nearest_other = min(
                    (distance(endpoint, positions[other_id]) for other_id in distractor_ids),
                    default=(
                        target_distance
                        + placement_buffer
                        + args.required_endpoint_margin_m
                        + args.endpoint_margin_scale_m
                    ),
                )
                robust_margin = nearest_other - target_distance - placement_buffer
                endpoint_margins.append(robust_margin)
                target_endpoint_margins[target_id].append(robust_margin)

                candidate_scores = {}
                for candidate_id in active_ids:
                    candidate_scores[candidate_id], _terms = candidate_motion_score(
                        robust_start,
                        endpoint,
                        positions[candidate_id],
                        corridor_intrusion_by_target[candidate_id],
                        args,
                    )
                best_distractor_score = max(
                    (candidate_scores[candidate_id] for candidate_id in distractor_ids),
                    default=(
                        candidate_scores[target_id]
                        - getattr(args, "required_score_margin", 0.20)
                        - getattr(args, "score_margin_scale", 0.50)
                    ),
                )
                raw_score_margin = candidate_scores[target_id] - best_distractor_score
                score_uncertainty = (
                    2.0
                    * args.robust_position_tolerance_m
                    * getattr(args, "score_endpoint_weight", 0.15)
                    / max(getattr(args, "score_endpoint_scale_m", 0.50), 1e-9)
                )
                robust_score_margin = raw_score_margin - score_uncertainty
                score_margins.append(robust_score_margin)
                target_score_margins[target_id].append(robust_score_margin)

                conservative_scores = dict(candidate_scores)
                conservative_scores[target_id] -= score_uncertainty
                belief = candidate_probabilities(conservative_scores)
                target_probability = belief[target_id]
                entropy = normalized_entropy(belief)
                target_probabilities.append(target_probability)
                prediction_entropies.append(entropy)
                target_probabilities_by_id[target_id].append(target_probability)
                target_entropies[target_id].append(entropy)
                if (
                    not found
                    and target_probability
                    >= getattr(args, "required_target_probability", 0.50)
                ):
                    separable_progress = progress
                    found = True
            first_separable.append(separable_progress)
            target_first_separable[target_id].append(separable_progress)

    target_min_angles = {
        target_id: min(values) if values else 0.0
        for target_id, values in target_angle_minima.items()
    }
    target_mean_endpoint_margins = {
        target_id: float(np.mean(values)) if values else -1.0
        for target_id, values in target_endpoint_margins.items()
    }
    target_mean_score_margins = {
        target_id: float(np.mean(values)) if values else -1.0
        for target_id, values in target_score_margins.items()
    }
    target_mean_probabilities = {
        target_id: float(np.mean(values)) if values else 0.0
        for target_id, values in target_probabilities_by_id.items()
    }
    target_mean_entropies = {
        target_id: float(np.mean(values)) if values else 1.0
        for target_id, values in target_entropies.items()
    }
    target_mean_first_separable = {
        target_id: float(np.mean(values)) if values else 1.0
        for target_id, values in target_first_separable.items()
    }
    corridor_crossing_mean = float(np.mean([
        row["corridor_crossing_count"] for row in corridor_rows
    ]))
    corridor_intrusion_mean = float(np.mean([
        row["corridor_total_intrusion_m"] for row in corridor_rows
    ]))
    angle_p10 = float(np.quantile(angles, 0.10)) if angles else 0.0
    endpoint_p10 = float(np.quantile(endpoint_margins, 0.10)) if endpoint_margins else -1.0
    score_margin_p10 = float(np.quantile(score_margins, 0.10)) if score_margins else -1.0
    target_probability_p10 = (
        float(np.quantile(target_probabilities, 0.10)) if target_probabilities else 0.0
    )
    prediction_entropy_p90 = (
        float(np.quantile(prediction_entropies, 0.90)) if prediction_entropies else 1.0
    )
    visual_min = min(visual_clearances, default=0.0)
    worst_target_endpoint_margin = min(target_mean_endpoint_margins.values(), default=-1.0)
    worst_target_score_margin = min(target_mean_score_margins.values(), default=-1.0)
    worst_target_probability = min(target_mean_probabilities.values(), default=0.0)
    minimum_angle = min(angles, default=0.0)
    target_count = float(max(1, len(stages)))

    penalties = {
        "first_separable": args.weight_analytical_first_separable * float(np.mean(first_separable)),
        "worst_target_first_separable": (
            args.weight_analytical_worst_target
            * max(target_mean_first_separable.values(), default=1.0)
        ),
        "score_margin_shortfall": (
            getattr(args, "weight_analytical_score_margin", 0.0)
            * max(0.0, getattr(args, "required_score_margin", 0.20) - score_margin_p10)
            / max(getattr(args, "score_margin_scale", 0.50), 1e-9)
        ),
        "worst_target_score_margin_shortfall": (
            getattr(args, "weight_analytical_worst_score_margin", 0.0)
            * max(0.0, getattr(args, "required_score_margin", 0.20) - worst_target_score_margin)
            / max(getattr(args, "score_margin_scale", 0.50), 1e-9)
        ),
        "target_probability_shortfall": (
            getattr(args, "weight_analytical_target_probability", 8.0)
            * max(
                0.0,
                getattr(args, "required_target_probability", 0.50)
                - target_probability_p10,
            )
            / max(getattr(args, "required_target_probability", 0.50), 1e-9)
        ),
        "worst_target_probability_shortfall": (
            getattr(args, "weight_analytical_worst_target_probability", 8.0)
            * max(
                0.0,
                getattr(args, "required_target_probability", 0.50)
                - worst_target_probability,
            )
            / max(getattr(args, "required_target_probability", 0.50), 1e-9)
        ),
        "prediction_entropy": (
            getattr(args, "weight_analytical_entropy", 2.0)
            * prediction_entropy_p90
        ),
        "angle_shortfall": (
            args.weight_analytical_angle
            * max(0.0, args.required_angle_separation_deg - angle_p10)
            / max(args.required_angle_separation_deg, 1e-9)
        ),
        "worst_angle_shortfall": (
            args.weight_analytical_worst_angle
            * max(0.0, args.required_angle_separation_deg - minimum_angle)
            / max(args.required_angle_separation_deg, 1e-9)
        ),
        "endpoint_shortfall": (
            args.weight_analytical_endpoint
            * max(0.0, args.required_endpoint_margin_m - endpoint_p10)
            / max(args.endpoint_margin_scale_m, 1e-9)
        ),
        "worst_target_endpoint_shortfall": (
            args.weight_analytical_worst_endpoint
            * max(0.0, args.required_endpoint_margin_m - worst_target_endpoint_margin)
            / max(args.endpoint_margin_scale_m, 1e-9)
        ),
        "corridor_crossing": (
            args.weight_analytical_corridor
            * corridor_crossing_mean
            / target_count
        ),
        "corridor_intrusion": (
            args.weight_analytical_intrusion
            * corridor_intrusion_mean
            / max(args.endpoint_margin_scale_m, 1e-9)
        ),
        "visual_shortfall": (
            args.weight_analytical_visual
            * max(0.0, args.required_visual_clearance_m - visual_min)
            / max(args.required_visual_clearance_m, 1e-9)
        ),
        "travel": (
            args.weight_analytical_travel
            * float(np.mean(travel_distances))
            / max(args.travel_scale_m, 1e-9)
        ),
    }
    score = sum(penalties.values())
    metrics = {
        "objective_mode": "analytical",
        "objective": score,
        "target_sequence": [target_id for target_id, _active_ids in stages],
        "active_candidate_ids_by_stage": [active_ids for _target_id, active_ids in stages],
        "robust_start_samples": len(starts),
        "robust_start_radius_m": args.robust_start_radius_m,
        "robust_position_tolerance_m": args.robust_position_tolerance_m,
        "early_progress_values": list(args.early_progress_values),
        "mean_first_separable_progress": float(np.mean(first_separable)),
        "worst_target_first_separable_progress": max(target_mean_first_separable.values(), default=1.0),
        "angle_separation_min_deg": minimum_angle,
        "angle_separation_p10_deg": angle_p10,
        "endpoint_margin_mean_m": float(np.mean(endpoint_margins)) if endpoint_margins else -1.0,
        "endpoint_margin_p10_m": endpoint_p10,
        "score_margin_mean": float(np.mean(score_margins)) if score_margins else -1.0,
        "score_margin_p10": score_margin_p10,
        "worst_target_score_margin": worst_target_score_margin,
        "score_margin_positive_rate": (
            float(np.mean(np.asarray(score_margins) >= 0.0)) if score_margins else 0.0
        ),
        "target_probability_mean": (
            float(np.mean(target_probabilities)) if target_probabilities else 0.0
        ),
        "target_probability_p10": target_probability_p10,
        "worst_target_probability": worst_target_probability,
        "target_probability_threshold": getattr(args, "required_target_probability", 0.50),
        "prediction_entropy_mean": (
            float(np.mean(prediction_entropies)) if prediction_entropies else 1.0
        ),
        "prediction_entropy_p90": prediction_entropy_p90,
        "worst_target_endpoint_margin_m": worst_target_endpoint_margin,
        "endpoint_positive_rate": float(np.mean(np.asarray(endpoint_margins) >= 0.0)) if endpoint_margins else 0.0,
        "visual_clearance_min_m": visual_min,
        "visual_clearance_mean_m": float(np.mean(visual_clearances)) if visual_clearances else 0.0,
        "corridor_crossing_mean": corridor_crossing_mean,
        "corridor_crossing_max": max((row["corridor_crossing_count"] for row in corridor_rows), default=0),
        "corridor_intrusion_mean_m": corridor_intrusion_mean,
        "corridor_intrusion_worst_m": max((row["corridor_worst_intrusion_m"] for row in corridor_rows), default=0.0),
        "mean_target_distance_m": float(np.mean(travel_distances)),
        "target_min_angle_deg": target_min_angles,
        "target_mean_endpoint_margin_m": target_mean_endpoint_margins,
        "target_mean_score_margin": target_mean_score_margins,
        "target_mean_probability": target_mean_probabilities,
        "target_mean_normalized_entropy": target_mean_entropies,
        "target_mean_first_separable_progress": target_mean_first_separable,
        "penalties": penalties,
    }
    return score, metrics


def evaluate_surrogate(objects, start_xy, primitives, package, args):
    corridor = corridor_metrics(objects, start_xy, args)
    corridor_reference = getattr(args, "corridor_reference", None)
    if corridor_reference is not None:
        allowed_crossings = (
            args.max_corridor_crossings
            if args.max_corridor_crossings >= 0
            else corridor_reference["corridor_crossing_count"]
        )
        corridor["corridor_allowed_crossing_count"] = allowed_crossings
        if corridor["corridor_crossing_count"] > allowed_crossings:
            return float("inf"), dict(corridor, objective=float("inf"))
    else:
        corridor["corridor_allowed_crossing_count"] = corridor["corridor_crossing_count"]
    positions = {item["candidate_id"]: object_xy(item) for item in objects}
    episodes = []
    feature_rows = []
    choice_feature_groups = []
    trajectory_geometry_rows = []
    package_primitive_ids = set(str(value) for value in package.get("source_primitive_ids", []))
    canonical_primitives = [
        primitive for primitive in primitives
        if str(primitive.get("primitive_id") or "") in package_primitive_ids
    ]
    selected_primitives = primitives_by_target(primitives, args.primitives_per_target)
    for target_id in sorted(positions, key=int):
        target_primitives = canonical_primitives or selected_primitives.get(target_id) or []
        if args.primitive_selection == "replay_prefix":
            target_primitives = primitives[:max(1, args.primitives_per_target)]
        for primitive in target_primitives:
            history = transplant_trajectory(primitive, start_xy, positions[target_id])
            if len(history) < 2:
                continue
            ambiguity = trajectory_ambiguity_row(objects, target_id, history, args)
            if ambiguity is not None:
                trajectory_geometry_rows.append(ambiguity)
            episode = {
                "target_candidate_id": target_id,
                "duration": float(history[-1]["stamp"]),
                "target_distance_m": distance(start_xy, positions[target_id]),
                "snapshot_rows": [],
            }
            survival = 1.0
            for index in motion_progress_indices(history, args.surrogate_progress_values):
                prefix = history[: index + 1]
                features = feature_dict(objects, target_id, history=prefix, prompt_style=args.prompt_style)
                if features is None:
                    continue
                feature_rows.append(features)
                choice_feature_groups.append([
                    candidate_choice_feature_dict(
                        objects,
                        candidate_id,
                        history=prefix,
                        prompt_style=args.prompt_style,
                    )
                    for candidate_id in sorted(positions, key=int)
                ])
                episode["snapshot_rows"].append((
                    len(feature_rows) - 1,
                    float(prefix[-1]["stamp"]),
                    motion_progress_at_index(history, index),
                ))
            if episode["snapshot_rows"]:
                episodes.append(episode)

    if not feature_rows:
        return float("inf"), {}
    geometry_count = float(max(1, len(trajectory_geometry_rows)))
    trajectory_geometry = {
        "trajectory_endpoint_misleading_rate": sum(row["endpoint_misleading"] for row in trajectory_geometry_rows) / geometry_count,
        "trajectory_endpoint_margin_mean_m": sum(row["endpoint_target_margin_m"] for row in trajectory_geometry_rows) / geometry_count,
        "trajectory_endpoint_margin_worst_m": min((row["endpoint_target_margin_m"] for row in trajectory_geometry_rows), default=0.0),
        "trajectory_path_clearance_violation_rate": sum(row["path_clearance_violation"] for row in trajectory_geometry_rows) / geometry_count,
        "trajectory_path_clearance_worst_m": min((row["path_clearance_m"] for row in trajectory_geometry_rows), default=0.0),
    }
    trajectory_reference = getattr(args, "trajectory_reference", None)
    if trajectory_reference is not None:
        allowed_misleading = trajectory_reference["trajectory_endpoint_misleading_rate"] + args.trajectory_reference_rate_tolerance
        allowed_clearance = trajectory_reference["trajectory_path_clearance_violation_rate"] + args.trajectory_reference_rate_tolerance
        trajectory_geometry["trajectory_allowed_endpoint_misleading_rate"] = allowed_misleading
        trajectory_geometry["trajectory_allowed_path_clearance_violation_rate"] = allowed_clearance
        if (
            trajectory_geometry["trajectory_endpoint_misleading_rate"] > allowed_misleading
            or trajectory_geometry["trajectory_path_clearance_violation_rate"] > allowed_clearance
        ):
            return float("inf"), dict(corridor, **trajectory_geometry, objective=float("inf"))
    else:
        trajectory_geometry["trajectory_allowed_endpoint_misleading_rate"] = trajectory_geometry["trajectory_endpoint_misleading_rate"]
        trajectory_geometry["trajectory_allowed_path_clearance_violation_rate"] = trajectory_geometry["trajectory_path_clearance_violation_rate"]
    matrix = package["vectorizer"].transform(feature_rows)
    trust = ood_metrics(package, matrix, args)
    if not trust["ood_constraint_passed"]:
        return float("inf"), dict(trust, episodes=len(episodes), objective=float("inf"))
    probability_matrix = package["classifier"].predict_proba(matrix)
    latency_values = package["latency_model"].predict(matrix)
    estimator_probabilities = np.asarray([
        estimator.predict_proba(matrix)
        for estimator in package["classifier"].estimators_
    ])
    uncertainty_rows = np.mean(np.var(estimator_probabilities, axis=0), axis=1)
    uncertainty_mean = float(np.mean(uncertainty_rows))
    uncertainty_p95 = float(np.quantile(uncertainty_rows, 0.95))
    uncertainty_reference = getattr(args, "uncertainty_reference", None)
    if uncertainty_reference:
        uncertainty_allowed_mean = (
            uncertainty_reference["surrogate_uncertainty_mean"]
            * args.uncertainty_reference_ratio
            + args.uncertainty_reference_additive
        )
        uncertainty_allowed_p95 = (
            uncertainty_reference["surrogate_uncertainty_p95"]
            * args.uncertainty_reference_ratio
            + args.uncertainty_reference_additive
        )
    else:
        uncertainty_allowed_mean = uncertainty_mean * args.uncertainty_reference_ratio + args.uncertainty_reference_additive
        uncertainty_allowed_p95 = uncertainty_p95 * args.uncertainty_reference_ratio + args.uncertainty_reference_additive
    if uncertainty_mean > uncertainty_allowed_mean or uncertainty_p95 > uncertainty_allowed_p95:
        return float("inf"), dict(
            trust,
            episodes=len(episodes),
            objective=float("inf"),
            surrogate_uncertainty_mean=uncertainty_mean,
            surrogate_uncertainty_p95=uncertainty_p95,
            surrogate_uncertainty_allowed_mean=uncertainty_allowed_mean,
            surrogate_uncertainty_allowed_p95=uncertainty_allowed_p95,
        )
    class_indices = {name: index for index, name in enumerate(package["classifier"].classes_)}
    candidate_classifier = package.get("candidate_classifier")
    candidate_probability_matrix = (
        candidate_classifier.predict_proba(matrix)
        if candidate_classifier is not None
        else None
    )
    candidate_class_indices = (
        {str(name): index for index, name in enumerate(candidate_classifier.classes_)}
        if candidate_classifier is not None
        else {}
    )
    candidate_ids = sorted(positions, key=int)
    candidate_probability_rows = []
    choice_model = package.get("pairwise_choice_model") or package.get("candidate_choice_model")
    if choice_model is not None:
        coefficients = np.asarray(choice_model["coefficients"], dtype=np.float64)
        for feature_group in choice_feature_groups:
            choice_matrix = choice_model["vectorizer"].transform(feature_group)
            choice_matrix = choice_model["scaler"].transform(choice_matrix)
            utilities = choice_matrix.dot(coefficients)
            probabilities = np.exp(utilities - np.max(utilities))
            probabilities /= np.sum(probabilities)
            candidate_probability_rows.append({
                candidate_id: float(probability)
                for candidate_id, probability in zip(candidate_ids, probabilities)
            })
    elif candidate_probability_matrix is not None:
        for values in candidate_probability_matrix:
            candidate_probability_rows.append({
                candidate_id: float(values[candidate_class_indices[candidate_id]])
                if candidate_id in candidate_class_indices else 0.0
                for candidate_id in candidate_ids
            })

    episode_rows = []
    for episode in episodes:
        survival = 1.0
        expected_first = 0.0
        wrong_sum = 0.0
        no_sum = 0.0
        final_correct = 0.0
        previous_correct = None
        switch_proxy = 0.0
        correct_probabilities = []
        choice_margins = []
        wrong_choice_probabilities = []
        progress_values = []
        for row_index, observation_time, progress in episode["snapshot_rows"]:
            values = probability_matrix[row_index]
            p_correct = float(values[class_indices["correct_confident"]]) if "correct_confident" in class_indices else 0.0
            p_wrong = float(values[class_indices["wrong_confident"]]) if "wrong_confident" in class_indices else 0.0
            p_none = float(values[class_indices["not_confident"]]) if "not_confident" in class_indices else 0.0
            choice_row = candidate_probability_rows[row_index] if candidate_probability_rows else {}
            choice_correct = float(choice_row.get(episode["target_candidate_id"], p_correct))
            choice_wrong = max(
                (value for candidate_id, value in choice_row.items()
                 if candidate_id != episode["target_candidate_id"]),
                default=p_wrong,
            )
            correct_probabilities.append(choice_correct)
            choice_margins.append(choice_correct - choice_wrong)
            wrong_choice_probabilities.append(choice_wrong)
            progress_values.append(progress)
            latency = max(0.0, float(latency_values[row_index]))
            expected_first += survival * p_correct * (observation_time + latency)
            survival *= 1.0 - p_correct
            wrong_sum += p_wrong
            no_sum += p_none
            final_correct = p_correct
            if previous_correct is not None:
                switch_proxy += previous_correct * p_wrong + (1.0 - previous_correct) * p_correct
            previous_correct = p_correct
        expected_first += survival * (episode["duration"] + args.missed_decision_penalty_sec)
        episode_rows.append(
            {
                "target_candidate_id": episode["target_candidate_id"],
                "expected_first_correct_sec": expected_first,
                "expected_wrong_confident_count": wrong_sum,
                "expected_no_decision_count": no_sum,
                "expected_final_correct_probability": final_correct,
                "intent_switch_proxy": switch_proxy,
                "target_distance_m": episode["target_distance_m"],
                "correct_probabilities": correct_probabilities,
                "choice_margins": choice_margins,
                "wrong_choice_probabilities": wrong_choice_probabilities,
                "progress_values": progress_values,
            }
        )
    if not episode_rows:
        return float("inf"), {}
    mean = lambda key: sum(row[key] for row in episode_rows) / float(len(episode_rows))
    early_metrics = early_response_metrics(
        episode_rows,
        candidate_probability_rows,
        candidate_ids,
    )
    metrics = {
        "episodes": len(episode_rows),
        "mean_first_correct_sec": mean("expected_first_correct_sec"),
        "mean_wrong_confident_count": mean("expected_wrong_confident_count"),
        "mean_no_decision_count": mean("expected_no_decision_count"),
        "mean_final_correct_probability": mean("expected_final_correct_probability"),
        "mean_intent_switch_proxy": mean("intent_switch_proxy"),
        "mean_target_distance_m": mean("target_distance_m"),
        "surrogate_uncertainty_mean": uncertainty_mean,
        "surrogate_uncertainty_p95": uncertainty_p95,
        "surrogate_uncertainty_allowed_mean": uncertainty_allowed_mean,
        "surrogate_uncertainty_allowed_p95": uncertainty_allowed_p95,
        "surrogate_candidate_classifier_available": candidate_classifier is not None,
        "surrogate_conditional_choice_available": choice_model is not None,
        "surrogate_choice_model_version": (
            str(choice_model.get("version") or "unknown") if choice_model else "none"
        ),
        "surrogate_canonical_primitive_count": len(canonical_primitives),
        **early_metrics,
        **corridor,
        **trajectory_geometry,
        **trust,
    }
    early_terms = {
        "macro_error": args.weight_surrogate_macro_error
        * (1.0 - metrics["surrogate_macro_correct_probability"]),
        "worst_target_error": args.weight_surrogate_worst_target_error
        * (1.0 - metrics["surrogate_worst_target_correct_probability"]),
        "prediction_dominance": args.weight_surrogate_prediction_dominance
        * metrics["surrogate_prediction_dominance_excess"],
        "mean_first_separable": args.weight_surrogate_first_separable
        * metrics["surrogate_mean_first_separable_progress"],
        "worst_first_separable": args.weight_surrogate_worst_first_separable
        * metrics["surrogate_worst_target_first_separable_progress"],
        "wrong_after_evidence": args.weight_surrogate_wrong_after_evidence
        * metrics["surrogate_wrong_probability_after_evidence"],
        "progress_nonmonotonicity": args.weight_surrogate_nonmonotonicity
        * metrics["surrogate_progress_nonmonotonicity"],
        "ood": args.weight_ood * metrics["ood_tail_penalty"],
        "travel": args.weight_travel * metrics["mean_target_distance_m"],
    }
    if args.surrogate_objective_version == "early_balanced":
        score = sum(early_terms.values())
    else:
        score = (
            args.weight_first_correct * metrics["mean_first_correct_sec"]
            + args.weight_wrong_confident * metrics["mean_wrong_confident_count"]
            + args.weight_final_error * (1.0 - metrics["mean_final_correct_probability"])
            + args.weight_switch * metrics["mean_intent_switch_proxy"]
            + args.weight_travel * metrics["mean_target_distance_m"]
            + args.weight_ood * metrics["ood_tail_penalty"]
            + args.weight_uncertainty * metrics["surrogate_uncertainty_mean"]
            + args.weight_corridor_crossing * metrics["corridor_crossing_count"]
            + args.weight_corridor_intrusion * metrics["corridor_total_intrusion_m"]
            + args.weight_endpoint_misleading * metrics["trajectory_endpoint_misleading_rate"]
            + args.weight_path_clearance_violation * metrics["trajectory_path_clearance_violation_rate"]
            + args.weight_negative_endpoint_margin * max(0.0, -metrics["trajectory_endpoint_margin_mean_m"])
        )
    metrics["surrogate_objective_version"] = args.surrogate_objective_version
    metrics["surrogate_objective_terms"] = early_terms
    metrics["objective"] = score
    return score, metrics


def evaluate(objects, start_xy, primitives, package, args):
    if args.objective_mode == "analytical":
        return evaluate_analytical(objects, start_xy, args)
    return evaluate_surrogate(objects, start_xy, primitives, package, args)


def apply_motion_score_calibration(args, path):
    """Load empirically fitted VLM utility weights into analytical search."""
    if not path:
        return None
    calibration_path = os.path.abspath(os.path.expanduser(path))
    with open(calibration_path, "r", encoding="utf-8") as handle:
        calibration = json.load(handle)
    recommended = calibration.get("recommended_optimizer_arguments") or {}
    mapping = {
        "score_alignment_weight": "score_alignment_weight",
        "score_progress_weight": "score_progress_weight",
        "score_endpoint_weight": "score_endpoint_weight",
        "score_corridor_weight": "score_corridor_weight",
        "required_score_margin": "required_score_margin",
        "required_target_probability": "required_target_probability",
    }
    missing = [key for key in mapping if recommended.get(key) is None]
    if missing:
        raise ValueError(
            "motion score calibration is missing recommended values: {}".format(
                ",".join(missing)
            )
        )
    for source_key, attribute in mapping.items():
        setattr(args, attribute, float(recommended[source_key]))
    return {
        "path": calibration_path,
        "version": str(calibration.get("version") or "unknown"),
        "recommended_optimizer_arguments": {
            key: float(recommended[key]) for key in mapping
        },
    }


def draw(path, initial, optimized, start_xy, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    optimized_title = (
        "Explainable CASPER optimized"
        if args.objective_mode == "analytical"
        else "Surrogate CASPER optimized"
    )
    for axis, title, objects in zip(axes, ("Input layout", optimized_title), (initial, optimized)):
        axis.set_title(title)
        axis.set_xlim(args.x_min, args.x_max)
        axis.set_ylim(args.y_min, args.y_max)
        axis.set_aspect("equal")
        axis.grid(alpha=0.25)
        axis.scatter([start_xy[0]], [start_xy[1]], marker="*", s=160, color="black", label="plate/start")
        if args.robust_start_radius_m > 0.0:
            axis.add_patch(plt.Circle(
                start_xy,
                args.robust_start_radius_m,
                fill=False,
                linestyle=":",
                linewidth=1.5,
                color="black",
                label="robust start region",
            ))
        for item in objects:
            x_value, y_value = object_xy(item)
            circle = plt.Circle((x_value, y_value), float(item.get("radius_m", args.object_radius_m)), alpha=0.55)
            axis.add_patch(circle)
            axis.text(x_value, y_value, item.get("object_name") or item["candidate_id"], ha="center", va="center", fontsize=8)
        axis.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--objective-mode",
        choices=("analytical", "surrogate"),
        default="analytical",
        help="analytical uses explainable visual-motion geometry; surrogate reproduces the learned objective.",
    )
    parser.add_argument("--input-layout", required=True)
    parser.add_argument(
        "--proposal-anchor-layout",
        action="append",
        default=[],
        help=(
            "Additional calibrated layout used as a restart anchor. Repeat this option; "
            "anchors keep exploration inside observed layout regions."
        ),
    )
    parser.add_argument("--trajectory-library", default="")
    parser.add_argument("--surrogate-model", default="")
    parser.add_argument(
        "--min-surrogate-layout-rank-correlation",
        type=float,
        default=0.0,
        help=(
            "Reject a v4 surrogate whose held-out layout Spearman correlation is below this value. "
            "Use -1 only for diagnostic evaluation."
        ),
    )
    parser.add_argument(
        "--surrogate-objective-version",
        choices=("early_balanced", "legacy"),
        default="early_balanced",
        help="early_balanced optimizes early VLM evidence; legacy reproduces the previous mixed proxy.",
    )
    parser.add_argument("--output-layout", required=True)
    parser.add_argument("--output-image", default="")
    parser.add_argument("--history-output", default="")
    parser.add_argument("--shortlist-output", default="")
    parser.add_argument("--shortlist-size", type=int, default=10)
    parser.add_argument("--shortlist-min-distance-m", type=float, default=0.04)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7201)
    parser.add_argument("--prompt-style", default="realtime_motion")
    parser.add_argument("--primitives-per-target", type=int, default=8)
    parser.add_argument("--primitive-selection", choices=("balanced", "replay_prefix"), default="balanced")
    parser.add_argument("--snapshots-per-trajectory", type=int, default=5)
    parser.add_argument(
        "--surrogate-progress-values",
        default="0.15,0.30,0.45,0.60",
        help="Cumulative trajectory progress checkpoints used by the learned early-intent objective.",
    )
    parser.add_argument("--mutation-sigma-m", type=float, default=0.045)
    parser.add_argument("--restart-probability", type=float, default=0.15)
    parser.add_argument("--x-min", type=float, default=0.20)
    parser.add_argument("--x-max", type=float, default=0.90)
    parser.add_argument("--y-min", type=float, default=-0.40)
    parser.add_argument("--y-max", type=float, default=0.45)
    parser.add_argument("--label-safe-margin-m", type=float, default=0.05)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    parser.add_argument("--plate-radius-m", type=float, default=0.075)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.035)
    parser.add_argument("--max-displacement-m", type=float, default=0.20)
    parser.add_argument("--missed-decision-penalty-sec", type=float, default=5.0)
    parser.add_argument("--weight-first-correct", type=float, default=1.0)
    parser.add_argument("--weight-wrong-confident", type=float, default=8.0)
    parser.add_argument("--weight-final-error", type=float, default=10.0)
    parser.add_argument("--weight-switch", type=float, default=2.0)
    parser.add_argument("--weight-travel", type=float, default=1.0)
    parser.add_argument("--weight-ood", type=float, default=20.0)
    parser.add_argument("--weight-uncertainty", type=float, default=20.0)
    parser.add_argument("--weight-surrogate-macro-error", type=float, default=10.0)
    parser.add_argument("--weight-surrogate-worst-target-error", type=float, default=12.0)
    parser.add_argument("--weight-surrogate-prediction-dominance", type=float, default=0.0)
    parser.add_argument("--weight-surrogate-first-separable", type=float, default=8.0)
    parser.add_argument("--weight-surrogate-worst-first-separable", type=float, default=10.0)
    parser.add_argument("--weight-surrogate-wrong-after-evidence", type=float, default=8.0)
    parser.add_argument("--weight-surrogate-nonmonotonicity", type=float, default=8.0)
    parser.add_argument("--weight-corridor-crossing", type=float, default=6.0)
    parser.add_argument("--weight-corridor-intrusion", type=float, default=100.0)
    parser.add_argument("--trajectory-corridor-radius-m", type=float, default=0.035)
    parser.add_argument("--corridor-projection-min", type=float, default=0.05)
    parser.add_argument("--corridor-projection-max", type=float, default=0.95)
    parser.add_argument("--max-corridor-crossings", type=int, default=-1, help="Hard cap; -1 anchors the cap to the input layout.")
    parser.add_argument("--weight-endpoint-misleading", type=float, default=20.0)
    parser.add_argument("--weight-path-clearance-violation", type=float, default=12.0)
    parser.add_argument("--weight-negative-endpoint-margin", type=float, default=100.0)
    parser.add_argument("--trajectory-reference-rate-tolerance", type=float, default=0.0)
    parser.add_argument("--ood-threshold", type=float, default=0.0, help="Override the learned Mahalanobis threshold; 0 uses the training quantile.")
    parser.add_argument("--max-ood-exceedance-rate", type=float, default=1.0, help="Absolute safety cap applied in addition to the baseline-relative trust region.")
    parser.add_argument("--ood-reference-exceedance-tolerance", type=float, default=0.02)
    parser.add_argument("--ood-reference-distance-ratio", type=float, default=1.05)
    parser.add_argument("--uncertainty-reference-ratio", type=float, default=1.10)
    parser.add_argument("--uncertainty-reference-additive", type=float, default=0.005)
    parser.add_argument("--disable-ood-constraint", action="store_true")
    parser.add_argument(
        "--target-sequence",
        default="",
        help=(
            "Comma-separated intended candidate ids in task order. Completed targets are "
            "removed from later active candidate sets; empty preserves all-target evaluation."
        ),
    )
    parser.add_argument("--early-progress-values", default="0.05,0.10,0.15,0.20,0.30,0.40,0.50,0.65")
    parser.add_argument("--robust-start-radius-m", type=float, default=0.075)
    parser.add_argument("--robust-start-samples", type=int, default=9)
    parser.add_argument("--robust-position-tolerance-m", type=float, default=0.015)
    parser.add_argument("--required-angle-separation-deg", type=float, default=12.0)
    parser.add_argument("--required-endpoint-margin-m", type=float, default=0.01)
    parser.add_argument("--endpoint-margin-scale-m", type=float, default=0.10)
    parser.add_argument("--required-score-margin", type=float, default=0.20)
    parser.add_argument("--score-margin-scale", type=float, default=0.50)
    parser.add_argument("--required-target-probability", type=float, default=0.50)
    parser.add_argument("--score-alignment-weight", type=float, default=0.55)
    parser.add_argument("--score-progress-weight", type=float, default=0.30)
    parser.add_argument("--score-endpoint-weight", type=float, default=0.15)
    parser.add_argument("--score-corridor-weight", type=float, default=0.10)
    parser.add_argument(
        "--motion-score-calibration",
        default="",
        help=(
            "Calibration JSON produced by calibrate_casper_motion_score.py. "
            "Its fitted weights and confidence thresholds override score arguments."
        ),
    )
    parser.add_argument("--score-displacement-gate-m", type=float, default=0.05)
    parser.add_argument("--score-endpoint-scale-m", type=float, default=0.50)
    parser.add_argument("--required-visual-clearance-m", type=float, default=0.06)
    parser.add_argument("--travel-scale-m", type=float, default=0.50)
    parser.add_argument("--weight-analytical-first-separable", type=float, default=8.0)
    parser.add_argument("--weight-analytical-worst-target", type=float, default=10.0)
    parser.add_argument("--weight-analytical-score-margin", type=float, default=0.0)
    parser.add_argument("--weight-analytical-worst-score-margin", type=float, default=0.0)
    parser.add_argument("--weight-analytical-target-probability", type=float, default=8.0)
    parser.add_argument("--weight-analytical-worst-target-probability", type=float, default=8.0)
    parser.add_argument("--weight-analytical-entropy", type=float, default=2.0)
    parser.add_argument("--weight-analytical-angle", type=float, default=6.0)
    parser.add_argument("--weight-analytical-worst-angle", type=float, default=4.0)
    parser.add_argument("--weight-analytical-endpoint", type=float, default=2.0)
    parser.add_argument("--weight-analytical-worst-endpoint", type=float, default=2.0)
    parser.add_argument("--weight-analytical-corridor", type=float, default=6.0)
    parser.add_argument("--weight-analytical-intrusion", type=float, default=4.0)
    parser.add_argument("--weight-analytical-visual", type=float, default=4.0)
    parser.add_argument("--weight-analytical-travel", type=float, default=0.5)
    args = parser.parse_args()
    args.motion_score_calibration_metadata = apply_motion_score_calibration(
        args,
        args.motion_score_calibration,
    )
    try:
        args.early_progress_values = sorted(set(
            float(value.strip())
            for value in args.early_progress_values.split(",")
            if value.strip()
        ))
    except ValueError as exc:
        raise ValueError("--early-progress-values must be comma-separated numbers") from exc
    try:
        args.surrogate_progress_values = sorted(set(
            float(value.strip())
            for value in args.surrogate_progress_values.split(",")
            if value.strip()
        ))
    except ValueError as exc:
        raise ValueError("--surrogate-progress-values must be comma-separated numbers") from exc
    args.target_sequence = [
        value.strip() for value in args.target_sequence.split(",") if value.strip()
    ]
    if len(args.target_sequence) != len(set(args.target_sequence)):
        raise ValueError("--target-sequence cannot contain duplicate candidate ids")
    if not args.early_progress_values or any(
        value <= 0.0 or value >= 1.0 for value in args.early_progress_values
    ):
        raise ValueError("--early-progress-values must contain values strictly between 0 and 1")
    if not args.surrogate_progress_values or any(
        value <= 0.0 or value >= 1.0 for value in args.surrogate_progress_values
    ):
        raise ValueError("--surrogate-progress-values must contain values strictly between 0 and 1")
    if args.robust_start_samples < 1:
        raise ValueError("--robust-start-samples must be positive")
    if args.robust_start_radius_m < 0.0 or args.robust_position_tolerance_m < 0.0:
        raise ValueError("robustness radii must be non-negative")
    if args.required_score_margin < 0.0 or args.score_margin_scale <= 0.0:
        raise ValueError("score margin requirement must be non-negative and scale positive")
    if not 0.0 < args.required_target_probability <= 1.0:
        raise ValueError("--required-target-probability must be in (0, 1]")
    if args.score_displacement_gate_m <= 0.0 or args.score_endpoint_scale_m <= 0.0:
        raise ValueError("score displacement gate and endpoint scale must be positive")
    if min(
        args.score_alignment_weight,
        args.score_progress_weight,
        args.score_endpoint_weight,
        args.score_corridor_weight,
    ) < 0.0:
        raise ValueError("candidate score weights must be non-negative")
    if not 0.0 <= args.max_ood_exceedance_rate <= 1.0:
        raise ValueError("--max-ood-exceedance-rate must be in [0, 1]")
    if args.ood_reference_exceedance_tolerance < 0.0:
        raise ValueError("--ood-reference-exceedance-tolerance must be non-negative")
    if args.ood_reference_distance_ratio < 1.0:
        raise ValueError("--ood-reference-distance-ratio must be at least 1")
    if args.uncertainty_reference_ratio < 1.0 or args.uncertainty_reference_additive < 0.0:
        raise ValueError("uncertainty trust-region parameters must be non-negative and ratio >= 1")
    if args.shortlist_size < 1 or args.shortlist_min_distance_m < 0.0:
        raise ValueError("shortlist size must be positive and minimum distance non-negative")
    if args.samples < 0:
        raise ValueError("--samples must be non-negative; use 0 for evaluation only")

    raw, initial, start_xy = load_layout(args.input_layout, args.object_radius_m)
    restart_layouts = [copy_objects(initial)]
    expected_ids = sorted(str(item["candidate_id"]) for item in initial)
    for anchor_path in args.proposal_anchor_layout:
        _anchor_raw, anchor_objects, _anchor_start = load_layout(
            anchor_path,
            args.object_radius_m,
        )
        anchor_ids = sorted(str(item["candidate_id"]) for item in anchor_objects)
        if anchor_ids != expected_ids:
            raise ValueError(
                "proposal anchor candidate ids do not match input layout: {}".format(anchor_path)
            )
        restart_layouts.append(copy_objects(anchor_objects))
    primitives = []
    package = None
    if args.objective_mode == "surrogate":
        if not args.trajectory_library or not args.surrogate_model:
            raise ValueError("surrogate mode requires --trajectory-library and --surrogate-model")
        primitives = read_jsonl([args.trajectory_library])
        package = joblib.load(os.path.expanduser(args.surrogate_model))
        if package.get("version") not in (
            "casper_outcome_surrogate_v1",
            "casper_outcome_surrogate_v2",
            "casper_outcome_surrogate_v3",
            "casper_outcome_surrogate_v4",
        ):
            raise ValueError("unsupported surrogate model")
        pairwise_model = package.get("pairwise_choice_model") or {}
        ranking = pairwise_model.get("layout_ranking_validation") or {}
        if pairwise_model and (
            float(ranking.get("spearman_rank_correlation", -1.0))
            < args.min_surrogate_layout_rank_correlation
        ):
            raise ValueError(
                "surrogate failed held-out layout ranking validation: spearman={:.3f} < {:.3f}".format(
                    float(ranking.get("spearman_rank_correlation", -1.0)),
                    args.min_surrogate_layout_rank_correlation,
                )
            )
    rng = random.Random(args.seed)
    args.ood_reference = None
    args.uncertainty_reference = None
    args.corridor_reference = None
    args.trajectory_reference = None
    reference = copy_objects(initial)
    best = repair_bounds(initial, args)
    if not feasible(best, start_xy, reference, args):
        raise RuntimeError("input layout cannot be repaired into the configured safe region; relax max displacement or clearance")
    best_score, best_metrics = evaluate(best, start_xy, primitives, package, args)
    if not math.isfinite(best_score):
        raise RuntimeError(
            "input layout cannot be evaluated in {} mode: {}."
            .format(args.objective_mode, json.dumps(best_metrics, sort_keys=True))
        )
    baseline_score = best_score
    baseline_metrics = dict(best_metrics)
    if args.objective_mode == "surrogate":
        args.corridor_reference = {
            "corridor_crossing_count": best_metrics["corridor_crossing_count"],
        }
        args.trajectory_reference = {
            key: best_metrics[key]
            for key in (
                "trajectory_endpoint_misleading_rate",
                "trajectory_path_clearance_violation_rate",
            )
        }
        args.ood_reference = {
            key: best_metrics[key]
            for key in (
                "ood_exceedance_rate",
                "ood_distance_mean",
                "ood_distance_p95",
                "ood_distance_max",
            )
        }
        args.uncertainty_reference = {
            key: best_metrics[key]
            for key in ("surrogate_uncertainty_mean", "surrogate_uncertainty_p95")
        }
    history = [{"sample": 0, "objective": best_score, **best_metrics}]
    trusted_candidates = [{
        "sample": 0,
        "objective": best_score,
        "metrics": dict(best_metrics),
        "objects": copy_objects(best),
    }]
    valid = 0
    ood_rejected = 0
    corridor_rejected = 0
    trajectory_rejected = 0
    for sample in range(1, args.samples + 1):
        candidate = proposal(best, reference, rng, args, restart_layouts=restart_layouts)
        if not feasible(candidate, start_xy, reference, args):
            continue
        valid += 1
        score, metrics = evaluate(candidate, start_xy, primitives, package, args)
        if not math.isfinite(score):
            if args.objective_mode == "analytical":
                trajectory_rejected += 1
            elif "trajectory_endpoint_misleading_rate" in metrics and "ood_available" not in metrics:
                trajectory_rejected += 1
            elif "corridor_crossing_count" in metrics and "ood_available" not in metrics:
                corridor_rejected += 1
            else:
                ood_rejected += 1
            continue
        trusted_candidates.append({
            "sample": sample,
            "objective": score,
            "metrics": dict(metrics),
            "objects": copy_objects(candidate),
        })
        if score < best_score:
            best, best_score, best_metrics = candidate, score, metrics
            history.append({"sample": sample, "objective": score, **metrics})

    output = {
        "version": (
            "casper_explainable_optimized_layout_v2"
            if args.objective_mode == "analytical"
            else "casper_offline_optimized_layout_v1"
        ),
        "condition_id": "casper_offline_optimized_seed{}".format(args.seed),
        "objective_mode": args.objective_mode,
        "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
        "surrogate_model": os.path.abspath(os.path.expanduser(args.surrogate_model)) if args.surrogate_model else "",
        "trajectory_library": os.path.abspath(os.path.expanduser(args.trajectory_library)) if args.trajectory_library else "",
        "motion_score_calibration": args.motion_score_calibration_metadata,
        "plate_xy": list(start_xy),
        "plate_radius_m": args.plate_radius_m,
        "objects": best,
        "baseline_objective": baseline_score,
        "baseline_metrics": baseline_metrics,
        "objective": best_score,
        "objective_improvement": baseline_score - best_score,
        "metrics": best_metrics,
        "search": {
            "requested_samples": args.samples,
            "geometrically_valid_samples": valid,
            "ood_rejected_samples": ood_rejected,
            "corridor_rejected_samples": corridor_rejected,
            "trajectory_rejected_samples": trajectory_rejected,
            "trusted_samples": valid - ood_rejected - corridor_rejected - trajectory_rejected,
            "seed": args.seed,
            "objective_mode": args.objective_mode,
            "proposal_anchor_layouts": [
                os.path.abspath(os.path.expanduser(path))
                for path in args.proposal_anchor_layout
            ],
            "ood_reference": args.ood_reference,
            "ood_reference_exceedance_tolerance": args.ood_reference_exceedance_tolerance,
            "ood_reference_distance_ratio": args.ood_reference_distance_ratio,
            "uncertainty_reference": args.uncertainty_reference,
            "uncertainty_reference_ratio": args.uncertainty_reference_ratio,
            "uncertainty_reference_additive": args.uncertainty_reference_additive,
        },
        "label_safe_margin_m": args.label_safe_margin_m,
    }
    if args.objective_mode == "surrogate":
        output["baseline_surrogate_metrics"] = baseline_metrics
        output["surrogate_metrics"] = best_metrics
    output_path = os.path.abspath(os.path.expanduser(args.output_layout))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.history_output:
        history_path = os.path.abspath(os.path.expanduser(args.history_output))
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    shortlist = diverse_shortlist(
        trusted_candidates,
        args.shortlist_size,
        args.shortlist_min_distance_m,
    )
    if args.shortlist_output:
        shortlist_path = os.path.abspath(os.path.expanduser(args.shortlist_output))
        os.makedirs(os.path.dirname(shortlist_path), exist_ok=True)
        shortlist_payload = {
            "version": "casper_offline_layout_shortlist_v1",
            "source_layout": os.path.abspath(os.path.expanduser(args.input_layout)),
            "objective_mode": args.objective_mode,
            "surrogate_model": os.path.abspath(os.path.expanduser(args.surrogate_model)) if args.surrogate_model else "",
            "trajectory_library": os.path.abspath(os.path.expanduser(args.trajectory_library)) if args.trajectory_library else "",
            "plate_xy": list(start_xy),
            "minimum_layout_rms_distance_m": args.shortlist_min_distance_m,
            "candidates": shortlist,
        }
        with open(shortlist_path, "w", encoding="utf-8") as handle:
            json.dump(shortlist_payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if args.output_image:
        image_path = os.path.abspath(os.path.expanduser(args.output_image))
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        draw(image_path, initial, best, start_xy, args)
    print(json.dumps({
        "objective": best_score,
        "metrics": best_metrics,
        "geometrically_valid_samples": valid,
        "ood_rejected_samples": ood_rejected,
        "corridor_rejected_samples": corridor_rejected,
        "trajectory_rejected_samples": trajectory_rejected,
        "trusted_samples": valid - ood_rejected - corridor_rejected - trajectory_rejected,
        "shortlist_size": len(shortlist),
        "output": output_path,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
