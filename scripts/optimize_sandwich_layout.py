#!/usr/bin/env python3
"""Optimize sandwich-piece tabletop layouts for intent separability.

This is a small, robot-facing optimizer for the sandwich experiments. It uses
the same idea as the senior branch's trajectory-margin workspace optimization:
score a layout by how separable the user's joystick trajectory is for each
candidate goal, then search for a layout with better worst-case margin.

The script is intentionally offline and ROS-free. It reads the candidate
metadata and manual-label YAML, then writes JSON plus a top-down PNG.
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.stats import norm

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_METADATA = os.path.join(
    PROJECT_ROOT, "config", "sandwich_candidate_metadata.example.yaml")
DEFAULT_LABELS = os.path.join(
    PROJECT_ROOT, "config", "sandwich_manual_labels.yaml")
DEFAULT_OUTPUT_JSON = os.path.join(
    PROJECT_ROOT, "results", "sandwich_layout_optimization.json")
DEFAULT_OUTPUT_PNG = os.path.join(
    PROJECT_ROOT, "results", "sandwich_layout_optimization.png")


@dataclass
class Candidate:
    candidate_id: str
    object_name: str
    radius_m: float
    initial_xy: np.ndarray


def _parse_xy(value) -> Optional[np.ndarray]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return np.array([float(value[0]), float(value[1])], dtype=np.float64)
        except Exception:
            return None
    return None


def load_manual_labels(path: str) -> Dict[str, dict]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    objects = raw.get("objects") if isinstance(raw.get("objects"), dict) else {}
    out = {}
    for key, item in objects.items():
        if not isinstance(item, dict):
            continue
        xy = _parse_xy(item.get("center_xy"))
        if xy is None:
            continue
        out[str(key)] = {
            "center_xy": xy,
            "radius_m": float(item.get("observed_radius_m", 0.0) or 0.0),
            "object_name": str(item.get("object_name") or ""),
        }
    return out


def load_candidates(metadata_path: str,
                    label_path: str,
                    candidate_ids: Sequence[str]) -> List[Candidate]:
    with open(metadata_path, "r", encoding="utf-8") as handle:
        meta_raw = yaml.safe_load(handle) or {}
    meta = meta_raw.get("candidate_objects") or meta_raw.get("tag_objects") or {}
    labels = load_manual_labels(label_path)

    candidates = []
    for cid in candidate_ids:
        cid = str(cid)
        item = meta.get(cid) or meta.get(int(cid)) if cid.isdigit() else meta.get(cid)
        if not isinstance(item, dict):
            raise RuntimeError(f"Candidate {cid} missing in {metadata_path}")
        label = labels.get(cid, {})
        xy = label.get("center_xy")
        if xy is None:
            xy = _parse_xy(item.get("staging_zone_center_xy"))
        if xy is None:
            raise RuntimeError(
                f"Candidate {cid} has no manual center_xy or staging_zone_center_xy")
        radius = float(label.get("radius_m", 0.0) or 0.0)
        if radius <= 0.0:
            radius = float(item.get("nominal_radius_m", 0.03) or 0.03)
        candidates.append(Candidate(
            candidate_id=cid,
            object_name=str(item.get("object_name") or cid),
            radius_m=max(radius, 0.01),
            initial_xy=np.asarray(xy, dtype=np.float64),
        ))
    return candidates


def load_positions_from_layout_json(path: str,
                                    layout_key: str,
                                    candidates: Sequence[Candidate]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    layout = payload.get(layout_key)
    if not isinstance(layout, dict):
        raise RuntimeError(f"{path} has no object {layout_key}")
    positions = []
    for candidate in candidates:
        item = layout.get(candidate.candidate_id)
        xy = item.get("xy") if isinstance(item, dict) else None
        if not isinstance(xy, (list, tuple)) or len(xy) < 2:
            raise RuntimeError(
                f"Layout {layout_key} is missing candidate {candidate.candidate_id}")
        positions.append([float(xy[0]), float(xy[1])])

    radii = None
    payload_ids = [str(value) for value in payload.get("candidate_ids", [])]
    payload_radii = payload.get("radii_m", [])
    if len(payload_ids) == len(payload_radii):
        radius_by_id = {
            candidate_id: float(radius)
            for candidate_id, radius in zip(payload_ids, payload_radii)
        }
        radii = np.asarray(
            [radius_by_id.get(candidate.candidate_id, candidate.radius_m) for candidate in candidates],
            dtype=np.float64,
        )
    return np.asarray(positions, dtype=np.float64), radii


def unit(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        return np.zeros_like(vec)
    return vec / n


def direction_separability_score(positions: np.ndarray,
                                 start_xy: np.ndarray,
                                 alpha: float,
                                 sigma: float,
                                 steps: int,
                                 step_size: float) -> Tuple[float, List[float]]:
    n = len(positions)
    alpha_g = alpha / max(n - 1, 1)
    z = float(norm.ppf(1.0 - alpha_g))
    per_goal = []
    for i in range(n):
        pos = np.asarray(start_xy, dtype=np.float64).copy()
        traj = []
        for _ in range(steps):
            traj.append(pos.copy())
            diff = positions[i] - pos
            dist = float(np.linalg.norm(diff))
            if dist < step_size:
                pos = positions[i].copy()
            else:
                pos = pos + step_size * diff / max(dist, 1e-9)
        trajectory = np.asarray(traj, dtype=np.float64)
        offsets = positions[:, None, :] - trajectory[None, :, :]
        norms = np.linalg.norm(offsets, axis=2, keepdims=True)
        directions = np.divide(
            offsets,
            norms,
            out=np.zeros_like(offsets),
            where=norms >= 1e-9,
        )
        deltas = directions - directions[i:i + 1]
        v = np.sum(deltas * deltas, axis=(1, 2)) / max(sigma * sigma, 1e-12)
        margins = 0.5 * v - z * np.sqrt(np.maximum(v, 1e-12))
        margins[i] = float("inf")
        per_goal.append(float(np.min(margins)))
    return float(min(per_goal)), per_goal


def _path_cost_delta_at_endpoint(end_xy: np.ndarray,
                                 traj_base: np.ndarray,
                                 goal_i: np.ndarray,
                                 goal_j: np.ndarray,
                                 d_start_i: float,
                                 d_start_j: float) -> float:
    traj = np.vstack([traj_base, end_xy.reshape(1, 2)])
    length = float(np.linalg.norm(traj[1:] - traj[:-1], axis=1).sum())
    dr_i = float(np.linalg.norm(end_xy - goal_i)) + 1e-6
    dr_j = float(np.linalg.norm(end_xy - goal_j))
    return (length + dr_j) / d_start_j - (length + dr_i) / d_start_i


def trajectory_margin_score(positions: np.ndarray,
                            start_xy: np.ndarray,
                            alpha: float,
                            beta: float,
                            sigma_u: float,
                            dt: float,
                            steps: int,
                            step_size: float,
                            horizon_mode: str) -> Tuple[float, List[float]]:
    n = len(positions)
    alpha_g = alpha / max(n - 1, 1)
    z = float(norm.ppf(1.0 - alpha_g))
    per_goal = []
    for i in range(n):
        goal_i = positions[i]
        d_start_i = float(np.linalg.norm(goal_i - start_xy)) + 1e-6
        if horizon_mode == "distance":
            n_steps = min(int(math.ceil(d_start_i / max(step_size, 1e-9))), steps)
            n_steps = max(2, n_steps)
        else:
            n_steps = max(2, steps)
        t = np.linspace(0.0, 1.0, n_steps)
        traj = start_xy.reshape(1, 2) + t.reshape(-1, 1) * (goal_i - start_xy)
        length = float(np.linalg.norm(traj[1:] - traj[:-1], axis=1).sum())
        cost_i = (length + float(np.linalg.norm(traj[-1] - goal_i)) + 1e-6) / d_start_i
        worst = float("inf")
        for j in range(n):
            if i == j:
                continue
            goal_j = positions[j]
            d_start_j = float(np.linalg.norm(goal_j - start_xy)) + 1e-6
            cost_j = (length + float(np.linalg.norm(traj[-1] - goal_j))) / d_start_j
            margin = beta * (cost_j - cost_i)

            eps = 1e-4
            grad_sq = 0.0
            base = traj[:-1]
            end = traj[-1]
            for dim in range(2):
                e = np.zeros(2, dtype=np.float64)
                e[dim] = eps
                plus = _path_cost_delta_at_endpoint(
                    end + e, base, goal_i, goal_j, d_start_i, d_start_j)
                minus = _path_cost_delta_at_endpoint(
                    end - e, base, goal_i, goal_j, d_start_i, d_start_j)
                grad = (plus - minus) / (2.0 * eps)
                grad_sq += float(grad * grad)
            var = (beta * beta) * float(n_steps) * (sigma_u ** 2) * (dt ** 2) * grad_sq
            worst = min(worst, margin - z * math.sqrt(max(var, 1e-12)))
        per_goal.append(worst)
    return float(min(per_goal)), per_goal


def min_separation_penalty(positions: np.ndarray,
                           radii: np.ndarray,
                           clearance: float) -> float:
    penalty = 0.0
    n = len(positions)
    for i in range(n):
        for j in range(i + 1, n):
            min_dist = float(radii[i] + radii[j] + clearance)
            dist = float(np.linalg.norm(positions[i] - positions[j]))
            if dist < min_dist:
                penalty += (min_dist - dist) ** 2
    return penalty


def min_surface_clearance(positions: np.ndarray, radii: np.ndarray) -> float:
    clearance = float("inf")
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            value = (
                float(np.linalg.norm(positions[i] - positions[j]))
                - float(radii[i] + radii[j])
            )
            clearance = min(clearance, value)
    return clearance


def layout_features(positions: np.ndarray, start_xy: np.ndarray) -> Tuple[float, float]:
    dists = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            dists.append(float(np.linalg.norm(positions[i] - positions[j])))
    mean_dist = float(np.mean(dists)) if dists else 0.0
    centroid_offset = float(np.linalg.norm(np.mean(positions, axis=0) - start_xy))
    return mean_dist, centroid_offset


def circular_start_points(center: np.ndarray,
                          radius_m: float,
                          samples: int) -> List[np.ndarray]:
    """Return deterministic center, interior, and boundary samples for a disk."""
    center = np.asarray(center, dtype=np.float64)
    if radius_m <= 0.0 or samples <= 0:
        return [center.copy()]
    points = [center.copy()]
    boundary_count = max(8, int(math.ceil(samples * 0.6)))
    interior_count = max(0, int(samples) - boundary_count)
    for index in range(boundary_count):
        theta = 2.0 * math.pi * float(index) / float(boundary_count)
        points.append(center + radius_m * np.array([math.cos(theta), math.sin(theta)]))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(interior_count):
        fraction = math.sqrt(float(index + 1) / float(interior_count + 1))
        theta = golden_angle * float(index)
        points.append(
            center + radius_m * fraction * np.array([math.cos(theta), math.sin(theta)])
        )
    return points


def confusion_pair_indices_from_args(args, goal_count: int) -> List[Tuple[int, int]]:
    """Resolve ID pairs such as ``33:35`` into stable candidate indices."""
    candidate_ids = [
        value.strip() for value in str(args.candidate_ids).split(",")
        if value.strip()
    ][:goal_count]
    id_to_index = {candidate_id: index for index, candidate_id in enumerate(candidate_ids)}
    pairs = []
    seen = set()
    for item in str(args.confusion_pairs or "").split(","):
        item = item.strip()
        if not item:
            continue
        parts = [value.strip() for value in item.split(":")]
        if len(parts) != 2 or parts[0] not in id_to_index or parts[1] not in id_to_index:
            raise ValueError(
                "Bad --confusion-pairs item {!r}; expected candidate IDs such as "
                "33:35".format(item))
        pair = tuple(sorted((id_to_index[parts[0]], id_to_index[parts[1]])))
        if pair[0] == pair[1]:
            raise ValueError("--confusion-pairs cannot pair a candidate with itself")
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def robust_approach_geometry(positions: np.ndarray,
                             start_points: List[np.ndarray],
                             min_angle_deg: float,
                             min_corridor_clearance_m: float,
                             primary_goal_indices: List[int],
                             confusion_pairs: Optional[List[Tuple[int, int]]] = None,
                             min_confusion_pair_angle_deg: float = 0.0) -> dict:
    """Measure goal-ray ambiguity and clearance from non-target objects."""
    min_angle_rad = math.radians(max(float(min_angle_deg), 0.0))
    worst_angle_rad = math.pi
    worst_corridor_clearance = float("inf")
    angular_violation = 0.0
    corridor_violation = 0.0
    per_goal_angle = np.full(len(positions), math.pi, dtype=np.float64)
    per_goal_corridor = np.full(len(positions), float("inf"), dtype=np.float64)
    confusion_pairs = list(confusion_pairs or [])
    confusion_pair_angles = {pair: math.pi for pair in confusion_pairs}
    confusion_pair_violation = 0.0
    min_confusion_pair_angle_rad = math.radians(
        max(float(min_confusion_pair_angle_deg), 0.0))
    primary_goal_set = set(primary_goal_indices)
    pair_rows, pair_cols = np.triu_indices(len(positions), k=1)
    primary_pair_mask = np.asarray([
        i in primary_goal_set or j in primary_goal_set
        for i, j in zip(pair_rows, pair_cols)
    ], dtype=bool)

    for start in start_points:
        offsets = positions - np.asarray(start, dtype=np.float64)
        norms = np.linalg.norm(offsets, axis=1)
        directions = offsets / np.maximum(norms.reshape(-1, 1), 1e-9)
        cosine = np.clip(directions @ directions.T, -1.0, 1.0)
        angle_matrix = np.arccos(cosine)
        np.fill_diagonal(angle_matrix, np.inf)
        pair_angles = angle_matrix[pair_rows, pair_cols]
        worst_angle_rad = min(worst_angle_rad, float(np.min(pair_angles)))
        per_goal_angle = np.minimum(per_goal_angle, np.min(angle_matrix, axis=1))
        if min_angle_rad > 0.0:
            deficits = np.maximum(min_angle_rad - pair_angles[primary_pair_mask], 0.0)
            angular_violation += float(np.sum(deficits * deficits))
        for pair in confusion_pairs:
            pair_angle = float(angle_matrix[pair[0], pair[1]])
            confusion_pair_angles[pair] = min(
                confusion_pair_angles[pair], pair_angle)
            if min_confusion_pair_angle_rad > 0.0:
                deficit = max(min_confusion_pair_angle_rad - pair_angle, 0.0)
                confusion_pair_violation += deficit * deficit

        for i, target in enumerate(positions):
            if i not in primary_goal_set:
                continue
            segment = target - start
            segment_sq = float(segment @ segment)
            if segment_sq <= 1e-12:
                distances = np.linalg.norm(positions - start, axis=1)
            else:
                fractions = np.clip(
                    ((positions - start) @ segment) / segment_sq, 0.0, 1.0)
                closest = start + fractions.reshape(-1, 1) * segment
                distances = np.linalg.norm(positions - closest, axis=1)
            distances[i] = np.inf
            target_clearance = float(np.min(distances))
            worst_corridor_clearance = min(
                worst_corridor_clearance, target_clearance)
            per_goal_corridor[i] = min(
                per_goal_corridor[i], target_clearance)
            if min_corridor_clearance_m > 0.0:
                deficits = np.maximum(
                    min_corridor_clearance_m - distances, 0.0)
                finite = np.isfinite(distances)
                corridor_violation += float(np.sum(deficits[finite] ** 2))

    return {
        "min_start_angle_deg": math.degrees(worst_angle_rad),
        "per_goal_min_start_angle_deg": [
            math.degrees(float(value)) for value in per_goal_angle
        ],
        "angular_separation_violation": float(angular_violation),
        "min_confusion_pair_angle_deg": (
            min(math.degrees(value) for value in confusion_pair_angles.values())
            if confusion_pair_angles else 180.0
        ),
        "confusion_pair_angles_deg": {
            "{}:{}".format(i, j): math.degrees(value)
            for (i, j), value in confusion_pair_angles.items()
        },
        "confusion_pair_angle_violation": float(confusion_pair_violation),
        "min_corridor_clearance_m": float(worst_corridor_clearance),
        "per_goal_min_corridor_clearance_m": [
            float(value) for value in per_goal_corridor
        ],
        "corridor_clearance_violation": float(corridor_violation),
    }


def make_score_fn(args, radii: np.ndarray):
    start_xy = np.array([args.start_x, args.start_y], dtype=np.float64)
    candidate_ids = [value.strip() for value in args.candidate_ids.split(",") if value.strip()]
    requested_primary_ids = {
        value.strip() for value in args.primary_goal_ids.split(",") if value.strip()
    }
    primary_goal_indices = [
        index for index, candidate_id in enumerate(candidate_ids)
        if not requested_primary_ids or candidate_id in requested_primary_ids
    ]
    if not primary_goal_indices:
        raise ValueError("--primary-goal-ids does not match --candidate-ids")
    confusion_pairs = confusion_pair_indices_from_args(args, len(radii))
    plate_xy = np.array([args.plate_x, args.plate_y], dtype=np.float64)
    start_points = circular_start_points(
        start_xy, float(args.start_region_radius_m), int(args.start_region_samples))
    fixed_exclusion_points = []
    for item in str(args.extra_starts or "").split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bad --extra-starts item: {item}")
        point = np.array([float(parts[0]), float(parts[1])], dtype=np.float64)
        start_points.append(point)
        fixed_exclusion_points.append(point)
    if args.start_jitter_m > 0.0:
        j = float(args.start_jitter_m)
        start_points.extend([
            start_xy + np.array([j, 0.0], dtype=np.float64),
            start_xy + np.array([-j, 0.0], dtype=np.float64),
            start_xy + np.array([0.0, j], dtype=np.float64),
            start_xy + np.array([0.0, -j], dtype=np.float64),
        ])

    def score(positions: np.ndarray,
              initial_positions: Optional[np.ndarray] = None) -> Tuple[float, dict]:
        per_start = []
        for start in start_points:
            if args.objective == "direction_separability":
                raw_i, per_goal_i = direction_separability_score(
                    positions, start, args.alpha, args.direction_sigma,
                    args.steps, args.step_size)
            elif args.objective == "trajectory_margin":
                raw_i, per_goal_i = trajectory_margin_score(
                    positions, start, args.alpha, args.beta,
                    args.sigma_u, args.dt, args.steps, args.step_size,
                    args.trajectory_horizon_mode)
            else:
                raise ValueError(args.objective)
            primary_raw = min(per_goal_i[index] for index in primary_goal_indices)
            per_start.append({
                "start_xy": [float(start[0]), float(start[1])],
                "raw_objective": float(primary_raw),
                "all_goal_raw_objective": float(raw_i),
                "per_goal": [float(v) for v in per_goal_i],
            })
        raw = min(item["raw_objective"] for item in per_start)
        per_goal = min(per_start, key=lambda item: item["raw_objective"])["per_goal"]

        sep_pen = min_separation_penalty(positions, radii, args.clearance_m)
        surface_clearance = min_surface_clearance(positions, radii)
        approach_geometry = robust_approach_geometry(
            positions,
            start_points,
            args.min_start_angle_deg,
            args.min_corridor_clearance_m,
            primary_goal_indices,
            confusion_pairs,
            args.min_confusion_pair_angle_deg,
        )
        pick_to_plate = np.linalg.norm(positions - plate_xy, axis=1)
        plate_cost = float(np.mean(pick_to_plate))
        max_plate_cost = float(np.max(pick_to_plate))
        displacement_cost = 0.0
        max_displacement = 0.0
        displacement_violation = 0.0
        if initial_positions is not None:
            displacements = np.linalg.norm(positions - initial_positions, axis=1)
            displacement_cost = float(np.mean(displacements))
            max_displacement = float(np.max(displacements))
            if args.max_displacement_m > 0.0:
                excess = np.maximum(displacements - args.max_displacement_m, 0.0)
                displacement_violation = float(np.sum(excess ** 2))
        boundary_cost = 0.0
        robot_exclusion_cost = 0.0
        plate_exclusion_cost = 0.0
        reach_violation = 0.0
        for xy, radius in zip(positions, radii):
            xmin = args.x_min + args.edge_margin_m + radius
            xmax = args.x_max - args.edge_margin_m - radius
            ymin = args.y_min + args.edge_margin_m + radius
            ymax = args.y_max - args.edge_margin_m - radius
            if xy[0] < xmin:
                boundary_cost += (xmin - xy[0]) ** 2
            if xy[0] > xmax:
                boundary_cost += (xy[0] - xmax) ** 2
            if xy[1] < ymin:
                boundary_cost += (ymin - xy[1]) ** 2
            if xy[1] > ymax:
                boundary_cost += (xy[1] - ymax) ** 2
            for start in fixed_exclusion_points:
                min_home_dist = args.robot_exclusion_radius_m + radius
                d_home = float(np.linalg.norm(xy - start))
                if d_home < min_home_dist:
                    robot_exclusion_cost += (min_home_dist - d_home) ** 2
            if args.plate_radius_m > 0.0:
                min_plate_dist = args.plate_radius_m + args.plate_clearance_m + radius
                d_plate = float(np.linalg.norm(xy - plate_xy))
                if d_plate < min_plate_dist:
                    plate_exclusion_cost += (min_plate_dist - d_plate) ** 2
            if args.max_pick_distance_m > 0.0:
                for start in start_points:
                    excess = float(np.linalg.norm(xy - start)) - args.max_pick_distance_m
                    if excess > 0.0:
                        reach_violation += excess ** 2
        fitness = (
            raw
            - args.separation_penalty_weight * sep_pen
            - args.task_cost_weight * plate_cost
            - args.max_task_cost_weight * max_plate_cost
            - args.displacement_weight * displacement_cost
            - args.max_displacement_penalty_weight * displacement_violation
            - args.boundary_penalty_weight * boundary_cost
            - args.robot_exclusion_penalty_weight * robot_exclusion_cost
            - args.plate_exclusion_penalty_weight * plate_exclusion_cost
            - args.max_pick_distance_penalty_weight * reach_violation
            - args.angular_separation_penalty_weight
            * approach_geometry["angular_separation_violation"]
            - args.angular_separation_penalty_weight
            * approach_geometry["confusion_pair_angle_violation"]
            - args.corridor_clearance_penalty_weight
            * approach_geometry["corridor_clearance_violation"]
            + args.angle_margin_reward_weight
            * max(
                0.0,
                approach_geometry["min_start_angle_deg"]
                - args.min_start_angle_deg,
            )
            / max(args.min_start_angle_deg, 1.0)
            + args.corridor_margin_reward_weight
            * max(
                0.0,
                approach_geometry["min_corridor_clearance_m"]
                - args.min_corridor_clearance_m,
            )
            / max(args.min_corridor_clearance_m, 1e-3)
            + args.separation_margin_reward_weight
            * max(0.0, surface_clearance - args.clearance_m)
            / max(args.clearance_m, 1e-3)
        )
        return fitness, {
            "raw_objective": raw,
            "per_goal": per_goal,
            "per_start": per_start,
            "separation_penalty": sep_pen,
            "min_surface_clearance_m": surface_clearance,
            "mean_pick_to_plate_distance_m": plate_cost,
            "max_pick_to_plate_distance_m": max_plate_cost,
            "mean_displacement_from_initial_m": displacement_cost,
            "max_displacement_from_initial_m": max_displacement,
            "max_displacement_violation": displacement_violation,
            "boundary_penalty": boundary_cost,
            "robot_exclusion_penalty": robot_exclusion_cost,
            "plate_exclusion_penalty": plate_exclusion_cost,
            "max_pick_distance_violation": reach_violation,
            **approach_geometry,
            "primary_goal_ids": [candidate_ids[index] for index in primary_goal_indices],
            "start_point_count": len(start_points),
        }
    return score


def sample_valid_layout(rng: np.random.Generator,
                        initial_positions: np.ndarray,
                        n: int,
                        radii: np.ndarray,
                        args) -> np.ndarray:
    design_clearance = max(
        float(args.clearance_m),
        float(args.nominal_surface_clearance_m),
    )
    best = None
    best_penalty = float("inf")
    if not args.local_search:
        plate = np.array([args.plate_x, args.plate_y], dtype=np.float64)
        fixed_starts = [
            np.array([float(p.split(",")[0]), float(p.split(",")[1])], dtype=np.float64)
            for p in str(args.extra_starts or "").split(";") if p.strip()
        ]
        for _ in range(100):
            placed = []
            for i in range(n):
                xmin = args.x_min + args.edge_margin_m + radii[i]
                xmax = args.x_max - args.edge_margin_m - radii[i]
                ymin = args.y_min + args.edge_margin_m + radii[i]
                ymax = args.y_max - args.edge_margin_m - radii[i]
                accepted = None
                for _ in range(250):
                    proposal = np.array(
                        [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)],
                        dtype=np.float64,
                    )
                    if any(
                        float(np.linalg.norm(proposal - other))
                        < float(radii[i] + radii[j] + design_clearance)
                        for j, other in enumerate(placed)
                    ):
                        continue
                    if args.plate_radius_m > 0.0:
                        min_plate_dist = args.plate_radius_m + args.plate_clearance_m + radii[i]
                        if float(np.linalg.norm(proposal - plate)) < min_plate_dist:
                            continue
                    if any(
                        float(np.linalg.norm(proposal - start))
                        < args.robot_exclusion_radius_m + radii[i]
                        for start in fixed_starts
                    ):
                        continue
                    if args.max_pick_distance_m > 0.0 and any(
                        float(np.linalg.norm(proposal - start)) > args.max_pick_distance_m
                        for start in circular_start_points(
                            np.array([args.start_x, args.start_y], dtype=np.float64),
                            args.start_region_radius_m,
                            args.start_region_samples,
                        )
                    ):
                        continue
                    accepted = proposal
                    break
                if accepted is None:
                    break
                placed.append(accepted)
            if len(placed) == n:
                return np.asarray(placed, dtype=np.float64)

    for _ in range(500):
        pos = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            xmin = args.x_min + args.edge_margin_m + radii[i]
            xmax = args.x_max - args.edge_margin_m - radii[i]
            ymin = args.y_min + args.edge_margin_m + radii[i]
            ymax = args.y_max - args.edge_margin_m - radii[i]
            if xmin >= xmax or ymin >= ymax:
                raise RuntimeError("Bounds too small for edge margin and object radii")
            if args.local_search:
                proposal = initial_positions[i] + rng.normal(
                    loc=0.0,
                    scale=max(args.proposal_sigma_m, 1e-6),
                    size=2,
                )
                if args.max_displacement_m > 0.0:
                    delta = proposal - initial_positions[i]
                    d = float(np.linalg.norm(delta))
                    if d > args.max_displacement_m:
                        proposal = (
                            initial_positions[i]
                            + delta / max(d, 1e-9) * args.max_displacement_m
                        )
                pos[i, 0] = float(np.clip(proposal[0], xmin, xmax))
                pos[i, 1] = float(np.clip(proposal[1], ymin, ymax))
            else:
                pos[i, 0] = rng.uniform(xmin, xmax)
                pos[i, 1] = rng.uniform(ymin, ymax)
        pen = min_separation_penalty(pos, radii, design_clearance)
        for xy, radius in zip(pos, radii):
            for start in [
                np.array([float(p.split(",")[0]), float(p.split(",")[1])], dtype=np.float64)
                for p in str(args.extra_starts or "").split(";") if p.strip()
            ]:
                min_home_dist = args.robot_exclusion_radius_m + radius
                d_home = float(np.linalg.norm(xy - start))
                if d_home < min_home_dist:
                    pen += (min_home_dist - d_home) ** 2
            if args.plate_radius_m > 0.0:
                plate = np.array([args.plate_x, args.plate_y], dtype=np.float64)
                min_plate_dist = args.plate_radius_m + args.plate_clearance_m + radius
                d_plate = float(np.linalg.norm(xy - plate))
                if d_plate < min_plate_dist:
                    pen += (min_plate_dist - d_plate) ** 2
        if pen < best_penalty:
            best = pos
            best_penalty = pen
        if pen <= 1e-12:
            return pos
    return best


def project_layout_constraints(seed_positions: np.ndarray,
                               radii: np.ndarray,
                               args,
                               include_intent_geometry: bool = True,
                               reference_positions: Optional[np.ndarray] = None,
                               geometry_scale: float = 1.0,
                               ) -> Tuple[np.ndarray, bool, str]:
    """Project a layout onto smooth physical constraints with SLSQP."""
    seed_positions = np.asarray(seed_positions, dtype=np.float64)
    if reference_positions is not None:
        reference_positions = np.asarray(reference_positions, dtype=np.float64)
    n = len(seed_positions)
    design_clearance = max(
        float(args.clearance_m),
        float(args.nominal_surface_clearance_m),
    )
    placement_buffer = max(float(args.nominal_placement_buffer_m), 0.0)
    geometry_scale = float(np.clip(geometry_scale, 0.0, 1.0))
    physical_angle_deg = float(args.min_start_angle_deg)
    nominal_angle_deg = max(
        physical_angle_deg, float(args.nominal_start_angle_deg))
    design_angle_deg = (
        physical_angle_deg
        + geometry_scale * (nominal_angle_deg - physical_angle_deg)
    )
    physical_confusion_angle_deg = float(args.min_confusion_pair_angle_deg)
    nominal_confusion_angle_deg = max(
        physical_confusion_angle_deg,
        float(args.nominal_confusion_pair_angle_deg),
    )
    design_confusion_angle_deg = (
        physical_confusion_angle_deg
        + geometry_scale
        * (nominal_confusion_angle_deg - physical_confusion_angle_deg)
    )
    physical_corridor_m = float(args.min_corridor_clearance_m)
    nominal_corridor_m = max(
        physical_corridor_m, float(args.nominal_corridor_clearance_m))
    design_corridor_m = (
        physical_corridor_m
        + geometry_scale * (nominal_corridor_m - physical_corridor_m)
    )
    bounds = []
    for radius in radii:
        bounds.extend([
            (
                float(args.x_min + args.edge_margin_m + radius + placement_buffer),
                float(args.x_max - args.edge_margin_m - radius - placement_buffer),
            ),
            (
                float(args.y_min + args.edge_margin_m + radius + placement_buffer),
                float(args.y_max - args.edge_margin_m - radius - placement_buffer),
            ),
        ])

    task_starts = circular_start_points(
        np.array([args.start_x, args.start_y], dtype=np.float64),
        float(args.start_region_radius_m),
        int(args.start_region_samples),
    )
    if float(args.start_jitter_m) > 0.0:
        center = np.array([args.start_x, args.start_y], dtype=np.float64)
        jitter = float(args.start_jitter_m)
        task_starts.extend([
            center + np.array([jitter, 0.0], dtype=np.float64),
            center + np.array([-jitter, 0.0], dtype=np.float64),
            center + np.array([0.0, jitter], dtype=np.float64),
            center + np.array([0.0, -jitter], dtype=np.float64),
        ])
    fixed_starts = [
        np.array([float(p.split(",")[0]), float(p.split(",")[1])], dtype=np.float64)
        for p in str(args.extra_starts or "").split(";") if p.strip()
    ]
    plate = np.array([args.plate_x, args.plate_y], dtype=np.float64)
    primary_indices = primary_goal_indices_from_args(args, n)
    primary_set = set(primary_indices)
    confusion_pairs = confusion_pair_indices_from_args(args, n)
    minimum_angle_rad = math.radians(max(design_angle_deg, 0.0))
    maximum_pair_cosine = math.cos(minimum_angle_rad)
    minimum_confusion_angle_rad = math.radians(
        max(design_confusion_angle_deg, 0.0))
    maximum_confusion_pair_cosine = math.cos(minimum_confusion_angle_rad)
    minimum_corridor_sq = design_corridor_m ** 2

    def unpack(flat):
        return np.asarray(flat, dtype=np.float64).reshape(n, 2)

    def objective(flat):
        positions = unpack(flat)
        displacement = positions - seed_positions
        return float(np.sum(displacement * displacement))

    def inequalities(flat):
        positions = unpack(flat)
        values = []
        for i in range(n):
            for j in range(i + 1, n):
                required = float(radii[i] + radii[j] + design_clearance)
                delta = positions[i] - positions[j]
                values.append(float(delta @ delta) - required * required)
        for i, (xy, radius) in enumerate(zip(positions, radii)):
            if (
                reference_positions is not None
                and float(args.max_displacement_m) > 0.0
            ):
                displacement = xy - reference_positions[i]
                values.append(
                    float(args.max_displacement_m) ** 2
                    - float(displacement @ displacement)
                )
            if args.plate_radius_m > 0.0:
                required = float(
                    args.plate_radius_m + args.plate_clearance_m + radius
                    + placement_buffer)
                delta = xy - plate
                values.append(float(delta @ delta) - required * required)
            for start in fixed_starts:
                required = float(
                    args.robot_exclusion_radius_m + radius + placement_buffer)
                delta = xy - start
                values.append(float(delta @ delta) - required * required)
            if args.max_pick_distance_m > 0.0:
                limit_sq = max(
                    float(args.max_pick_distance_m) - placement_buffer, 0.0) ** 2
                for start in task_starts:
                    delta = xy - start
                    values.append(limit_sq - float(delta @ delta))
        if include_intent_geometry:
            for start in task_starts:
                offsets = positions - start
                norms = np.linalg.norm(offsets, axis=1)
                if minimum_angle_rad > 0.0:
                    for i in range(n):
                        for j in range(i + 1, n):
                            if i not in primary_set and j not in primary_set:
                                continue
                            denom = max(float(norms[i] * norms[j]), 1e-12)
                            pair_cosine = float(offsets[i] @ offsets[j]) / denom
                            values.append(maximum_pair_cosine - pair_cosine)
                if minimum_confusion_angle_rad > 0.0:
                    for i, j in confusion_pairs:
                        denom = max(float(norms[i] * norms[j]), 1e-12)
                        pair_cosine = float(offsets[i] @ offsets[j]) / denom
                        values.append(
                            maximum_confusion_pair_cosine - pair_cosine)
                if design_corridor_m > 0.0:
                    for i in primary_indices:
                        segment = positions[i] - start
                        segment_sq = max(float(segment @ segment), 1e-12)
                        for j in range(n):
                            if i == j:
                                continue
                            fraction = float(
                                (positions[j] - start) @ segment / segment_sq)
                            fraction = float(np.clip(fraction, 0.0, 1.0))
                            closest = start + fraction * segment
                            delta = positions[j] - closest
                            values.append(
                                float(delta @ delta) - minimum_corridor_sq)
        return np.asarray(values, dtype=np.float64)

    clipped = np.asarray([
        np.clip(value, low, high)
        for value, (low, high) in zip(seed_positions.reshape(-1), bounds)
    ], dtype=np.float64)
    result = minimize(
        objective,
        clipped,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": inequalities}],
        options={
            "maxiter": int(args.continuous_projection_maxiter),
            "ftol": float(args.continuous_projection_ftol),
            "disp": False,
        },
    )
    projected = unpack(result.x)
    feasible = bool(
        np.all(np.isfinite(projected))
        and np.min(inequalities(result.x), initial=0.0) >= -1e-7
    )
    return projected, feasible, str(result.message)


def project_layout_staged(seed_positions: np.ndarray,
                          radii: np.ndarray,
                          args,
                          reference_positions: Optional[np.ndarray] = None,
                          ) -> Tuple[np.ndarray, bool, bool, str]:
    """Project physical constraints, then progressively tighten intent geometry."""
    if args.continuous_projection_single_stage:
        projected, feasible, message = project_layout_constraints(
            seed_positions,
            radii,
            args,
            include_intent_geometry=True,
            reference_positions=reference_positions,
        )
        return projected, feasible, feasible, message
    physical, physical_feasible, physical_message = project_layout_constraints(
        seed_positions,
        radii,
        args,
        include_intent_geometry=False,
        reference_positions=reference_positions,
    )
    if not physical_feasible:
        return physical, False, False, physical_message
    projected = physical
    continuation_steps = max(
        1, int(args.continuous_projection_continuation_steps))
    for step in range(1, continuation_steps + 1):
        projected, feasible, message = project_layout_constraints(
            projected,
            radii,
            args,
            include_intent_geometry=True,
            reference_positions=reference_positions,
            geometry_scale=float(step) / float(continuation_steps),
        )
        if not feasible:
            return projected, False, True, message
    return projected, True, True, message


def optimize_map_elites_lite(initial_positions: np.ndarray,
                             radii: np.ndarray,
                             args) -> Tuple[np.ndarray, float, dict, List[dict]]:
    rng = np.random.default_rng(args.seed)
    score_fn = make_score_fn(args, radii)
    archive = {}
    history = []

    candidates = [initial_positions.copy()]
    projection_successes = 0
    projection_failures = 0
    physical_projection_successes = 0
    initial_projection_feasible = False
    projected_initial = initial_positions.copy()
    if args.continuous_projection_samples > 0:
        projected_initial, initial_projection_feasible, _, _ = (
            project_layout_staged(
                initial_positions,
                radii,
                args,
                reference_positions=initial_positions,
            )
        )
        if initial_projection_feasible:
            candidates.append(projected_initial)
    for _ in range(int(args.continuous_projection_samples)):
        if float(args.max_displacement_m) > 0.0:
            seed_center = (
                projected_initial
                if initial_projection_feasible
                else initial_positions
            )
            local_radius = min(
                float(args.max_displacement_m),
                max(float(args.proposal_sigma_m), 1e-6),
            )
            seed_radii = (
                local_radius
                * np.sqrt(rng.uniform(size=len(initial_positions)))
            )
            seed_angles = rng.uniform(
                0.0, 2.0 * math.pi, size=len(initial_positions))
            seed = seed_center + np.column_stack((
                seed_radii * np.cos(seed_angles),
                seed_radii * np.sin(seed_angles),
            ))
            displacement = seed - initial_positions
            displacement_norm = np.linalg.norm(
                displacement, axis=1, keepdims=True)
            displacement_scale = np.minimum(
                1.0,
                float(args.max_displacement_m)
                / np.maximum(displacement_norm, 1e-12),
            )
            seed = initial_positions + displacement * displacement_scale
            seed[:, 0] = np.clip(
                seed[:, 0],
                args.x_min + args.edge_margin_m + radii,
                args.x_max - args.edge_margin_m - radii,
            )
            seed[:, 1] = np.clip(
                seed[:, 1],
                args.y_min + args.edge_margin_m + radii,
                args.y_max - args.edge_margin_m - radii,
            )
        else:
            seed = np.column_stack((
                rng.uniform(
                    args.x_min + args.edge_margin_m + radii,
                    args.x_max - args.edge_margin_m - radii,
                ),
                rng.uniform(
                    args.y_min + args.edge_margin_m + radii,
                    args.y_max - args.edge_margin_m - radii,
                ),
            ))
        projected, feasible, physical_feasible, _ = project_layout_staged(
            seed,
            radii,
            args,
            reference_positions=initial_positions,
        )
        if physical_feasible:
            physical_projection_successes += 1
        if feasible:
            candidates.append(projected)
            projection_successes += 1
        else:
            projection_failures += 1
    for _ in range(args.samples):
        candidates.append(sample_valid_layout(
            rng, initial_positions, len(initial_positions), radii, args))

    best_pos = None
    best_fit = -float("inf")
    best_debug = {}
    ranked_candidates = []
    for idx, pos in enumerate(candidates):
        fit, debug = score_fn(pos, initial_positions=initial_positions)
        geometry_slack = layout_margin_score(debug, args)
        nominal_valid = layout_constraints_valid(debug, args)
        ranked_candidates.append(
            (float(fit), geometry_slack, nominal_valid, pos.copy()))
        feat = layout_features(pos, np.array([args.start_x, args.start_y], dtype=np.float64))
        key = (
            int(np.clip(math.floor((feat[0] - 0.05) / 0.035), 0, args.archive_bins - 1)),
            int(np.clip(math.floor(feat[1] / 0.035), 0, args.archive_bins - 1)),
        )
        if key not in archive or fit > archive[key][0]:
            archive[key] = (fit, pos.copy(), debug, feat)
        if fit > best_fit:
            best_fit = fit
            best_pos = pos.copy()
            best_debug = debug
        if idx % max(args.samples // 20, 1) == 0:
            history.append({
                "sample": idx,
                "best_fitness": float(best_fit),
                "archive_elites": len(archive),
            })

    if args.margin_refinement_samples > 0:
        feasible = [item for item in ranked_candidates if item[2]]
        if feasible:
            population_size = max(1, int(args.margin_refinement_elites))
            population = sorted(
                feasible, key=lambda item: item[1], reverse=True
            )[:population_size]
            for refinement_index in range(int(args.margin_refinement_samples)):
                parent = population[int(rng.integers(0, len(population)))][3]
                proposal = mutate_layout(
                    parent, radii, rng, args,
                    float(args.margin_refinement_sigma_m))
                if args.continuous_projection_samples > 0:
                    proposal, projected_ok, _, _ = project_layout_staged(
                        proposal,
                        radii,
                        args,
                        reference_positions=initial_positions,
                    )
                    if not projected_ok:
                        continue
                fit, debug = score_fn(
                    proposal, initial_positions=initial_positions)
                valid = layout_constraints_valid(debug, args)
                margin_score = layout_margin_score(debug, args)
                item = (float(fit), margin_score, valid, proposal.copy())
                ranked_candidates.append(item)
                if valid:
                    population.append(item)
                    population.sort(key=lambda value: value[1], reverse=True)
                    population = population[:population_size]
                    if fit > best_fit:
                        best_fit = float(fit)
                        best_pos = proposal.copy()
                        best_debug = debug
                if refinement_index % max(
                        int(args.margin_refinement_samples) // 10, 1) == 0:
                    history.append({
                        "sample": len(candidates) + refinement_index,
                        "best_fitness": float(best_fit),
                        "archive_elites": len(archive),
                        "stage": "margin_refinement",
                        "best_margin_score": float(population[0][1]),
                    })

    # Geometry limits are experiment constraints, not optional score hints.
    # Apply the feasibility gate in every search mode; previously the plain
    # MAP-Elites/local-search path could return a higher-scoring candidate that
    # violated --min-start-angle-deg or the nominal geometry thresholds.
    feasible_ranked = [item for item in ranked_candidates if item[2]]
    constraints_requested = any((
        float(args.min_start_angle_deg) > 0.0,
        float(args.nominal_start_angle_deg) > 0.0,
        float(args.min_confusion_pair_angle_deg) > 0.0,
        float(args.nominal_confusion_pair_angle_deg) > 0.0,
        float(args.min_corridor_clearance_m) > 0.0,
        float(args.nominal_corridor_clearance_m) > 0.0,
        float(args.nominal_surface_clearance_m) > float(args.clearance_m),
    ))
    if feasible_ranked:
        feasible_best = max(feasible_ranked, key=lambda item: item[0])
        best_fit = float(feasible_best[0])
        best_pos = feasible_best[3].copy()
        best_debug = score_fn(
            best_pos, initial_positions=initial_positions)[1]
    elif constraints_requested and args.robust_placement_samples <= 0:
        raise RuntimeError(
            "No nominally feasible layout satisfies the requested angle, "
            "corridor, and physical constraints; increase --samples, enable "
            "continuous projection, or relax the thresholds."
        )

    if args.robust_placement_samples > 0:
        shortlist_size = max(1, int(args.robust_rerank_top_k))
        feasible_candidates = [item for item in ranked_candidates if item[2]]
        if not feasible_candidates:
            raise RuntimeError(
                "Robust reranking found no nominally feasible layout; increase "
                "--samples or relax the physical constraints."
            )
        nominal_ranked = sorted(
            feasible_candidates, key=lambda item: item[0], reverse=True)
        slack_ranked = sorted(
            feasible_candidates, key=lambda item: item[1], reverse=True)
        shortlist = nominal_ranked[:shortlist_size] + slack_ranked[:shortlist_size]
        top_k = []
        seen = set()
        for nominal_fit, _, _, pos in shortlist:
            key = tuple(np.round(pos.reshape(-1), 9))
            if key in seen:
                continue
            seen.add(key)
            top_k.append((nominal_fit, pos))
        baseline_fit, _, baseline_valid, baseline_pos = ranked_candidates[0]
        baseline_key = tuple(np.round(baseline_pos.reshape(-1), 9))
        if baseline_valid and baseline_key not in seen:
            top_k.append((baseline_fit, baseline_pos.copy()))
        robust_rng = np.random.default_rng(int(args.seed) + 1000003)
        perturbations = sample_layout_perturbations(
            robust_rng,
            int(args.robust_placement_samples),
            len(initial_positions),
            float(args.robust_placement_sigma_m),
            float(args.robust_placement_max_m),
        )
        scenario_starts = sample_robust_starts(
            robust_rng,
            int(args.robust_placement_samples),
            np.array([args.start_x, args.start_y], dtype=np.float64),
            float(args.start_region_radius_m),
        )
        scenario_goals = sample_robust_goals(
            robust_rng,
            int(args.robust_placement_samples),
            primary_goal_indices_from_args(args, len(initial_positions)),
        )
        robust_results = []
        for nominal_fit, pos in top_k:
            robust_fit, robust_debug = robust_layout_score(
                pos,
                initial_positions,
                nominal_fit,
                score_fn,
                perturbations,
                scenario_starts,
                scenario_goals,
                args,
            )
            robust_results.append((robust_fit, pos.copy(), robust_debug))
        required_rate = float(args.robust_required_valid_rate)
        robust_results.sort(
            key=lambda item: robust_result_rank_key(item, required_rate),
            reverse=True,
        )
        robust_best = robust_results[0] if robust_results else None
        closed_loop_count = 0
        if robust_results and args.closed_loop_rerank_top_k > 0:
            meeting_requirement = [
                item for item in robust_results
                if (
                    float(item[2].get(
                        "robust_min_physical_component_valid_rate", 0.0))
                    >= required_rate
                    and float(item[2].get("robust_intent_valid_rate", 0.0))
                    >= required_rate
                )
            ]
            if meeting_requirement:
                closed_loop_pool = meeting_requirement
            else:
                best_reliability_key = robust_result_rank_key(
                    robust_results[0], required_rate)[:5]
                closed_loop_pool = [
                    item for item in robust_results
                    if robust_result_rank_key(item, required_rate)[:5]
                    == best_reliability_key
                ]
            closed_loop_count = min(
                len(closed_loop_pool), int(args.closed_loop_rerank_top_k))
            closed_loop_best = None
            for robust_fit, pos, robust_debug in closed_loop_pool[
                    :int(args.closed_loop_rerank_top_k)]:
                closed_loop_loss, closed_loop_debug = closed_loop_layout_loss(
                    pos, radii, args)
                combined_debug = dict(robust_debug)
                combined_debug.update(closed_loop_debug)
                candidate = (
                    closed_loop_loss,
                    robust_fit,
                    pos.copy(),
                    combined_debug,
                )
                if closed_loop_best is None or candidate[0] < closed_loop_best[0]:
                    closed_loop_best = candidate
            if closed_loop_best is not None:
                _, robust_fit, pos, debug = closed_loop_best
                robust_best = (robust_fit, pos, debug)
        if robust_best is not None:
            best_fit, best_pos, best_debug = robust_best
            history.append({
                "sample": len(candidates) - 1,
                "best_fitness": float(best_fit),
                "archive_elites": len(archive),
                "stage": "robust_rerank",
                "reranked_candidates": len(top_k),
                "closed_loop_reranked_candidates": min(
                    closed_loop_count, int(args.closed_loop_rerank_top_k)),
            })
    if args.continuous_projection_samples > 0:
        history.append({
            "stage": "continuous_projection",
            "requested": int(args.continuous_projection_samples),
            "successes": int(projection_successes),
            "failures": int(projection_failures),
            "physical_stage_successes": int(physical_projection_successes),
            "staged": not bool(args.continuous_projection_single_stage),
            "continuation_steps": int(
                args.continuous_projection_continuation_steps),
            "initial_layout_projection_feasible": bool(
                initial_projection_feasible),
            "nominally_feasible_candidates": int(sum(
                1 for item in ranked_candidates if item[2]
            )),
        })
    return best_pos, best_fit, best_debug, history


def layout_margin_score(debug: dict, args) -> float:
    design_clearance = max(
        float(args.clearance_m),
        float(args.nominal_surface_clearance_m),
    )
    return (
        float(debug["min_start_angle_deg"])
        / max(float(args.min_start_angle_deg), 1.0)
        + float(debug["min_corridor_clearance_m"])
        / max(float(args.min_corridor_clearance_m), 1e-3)
        + float(debug["min_surface_clearance_m"])
        / max(design_clearance, 1e-3)
    )


def mutate_layout(positions: np.ndarray,
                  radii: np.ndarray,
                  rng: np.random.Generator,
                  args,
                  sigma_m: float) -> np.ndarray:
    proposal = positions.copy()
    if rng.uniform() < 0.5:
        index = int(rng.integers(0, len(proposal)))
        proposal[index] += rng.normal(0.0, sigma_m, size=2)
    else:
        proposal += rng.normal(0.0, sigma_m, size=proposal.shape)
    for index, radius in enumerate(radii):
        proposal[index, 0] = float(np.clip(
            proposal[index, 0],
            args.x_min + args.edge_margin_m + radius,
            args.x_max - args.edge_margin_m - radius,
        ))
        proposal[index, 1] = float(np.clip(
            proposal[index, 1],
            args.y_min + args.edge_margin_m + radius,
            args.y_max - args.edge_margin_m - radius,
        ))
    return proposal


def sample_layout_perturbations(rng: np.random.Generator,
                                samples: int,
                                object_count: int,
                                sigma_m: float,
                                max_m: float) -> np.ndarray:
    """Generate common placement-error scenarios for fair layout comparison."""
    if samples <= 0:
        return np.zeros((0, object_count, 2), dtype=np.float64)
    perturbations = rng.normal(
        0.0,
        max(0.0, sigma_m),
        size=(samples, object_count, 2),
    )
    if max_m > 0.0:
        norms = np.linalg.norm(perturbations, axis=2, keepdims=True)
        scales = np.minimum(1.0, max_m / np.maximum(norms, 1e-12))
        perturbations *= scales
    return perturbations


def _lower_tail_cvar(values: Sequence[float], alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    count = max(1, int(math.ceil(len(values) * max(1e-6, min(1.0, alpha)))))
    return float(np.mean(values[:count]))


def sample_robust_starts(rng: np.random.Generator,
                         samples: int,
                         center: np.ndarray,
                         radius_m: float) -> np.ndarray:
    if samples <= 0 or radius_m <= 0.0:
        return np.repeat(center.reshape(1, 2), max(samples, 0), axis=0)
    radii = radius_m * np.sqrt(rng.uniform(size=samples))
    angles = rng.uniform(0.0, 2.0 * math.pi, size=samples)
    offsets = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return center.reshape(1, 2) + offsets


def sample_robust_goals(rng: np.random.Generator,
                        samples: int,
                        goal_indices: Sequence[int]) -> np.ndarray:
    """Return shuffled, approximately balanced intended-goal scenarios."""
    goal_indices = np.asarray(list(goal_indices), dtype=np.int64)
    if samples <= 0 or len(goal_indices) <= 0:
        return np.zeros((0,), dtype=np.int64)
    goals = goal_indices[np.arange(samples, dtype=np.int64) % len(goal_indices)]
    rng.shuffle(goals)
    return goals


def primary_goal_indices_from_args(args, goal_count: int) -> List[int]:
    candidate_ids = [
        value.strip() for value in args.candidate_ids.split(",") if value.strip()
    ]
    requested = {
        value.strip() for value in args.primary_goal_ids.split(",") if value.strip()
    }
    return [
        index for index, candidate_id in enumerate(candidate_ids[:goal_count])
        if not requested or candidate_id in requested
    ]


def layout_constraints_valid(debug: dict, args) -> bool:
    tolerance = 1e-7
    design_angle_deg = max(
        float(args.min_start_angle_deg),
        float(args.nominal_start_angle_deg),
    )
    design_corridor_m = max(
        float(args.min_corridor_clearance_m),
        float(args.nominal_corridor_clearance_m),
    )
    design_confusion_angle_deg = max(
        float(args.min_confusion_pair_angle_deg),
        float(args.nominal_confusion_pair_angle_deg),
    )
    geometry_ok = (
        float(debug["min_start_angle_deg"]) + tolerance
        >= design_angle_deg
        and float(debug["min_corridor_clearance_m"])
        + tolerance >= design_corridor_m
        and float(debug.get("min_confusion_pair_angle_deg", 180.0))
        + tolerance >= design_confusion_angle_deg
    )
    design_clearance = max(
        float(args.clearance_m),
        float(args.nominal_surface_clearance_m),
    )
    design_clearance_ok = (
        float(debug["min_surface_clearance_m"]) + tolerance >= design_clearance
    )
    physical_ok = all(
        float(debug.get(key, 0.0)) <= 1e-12
        for key in (
            "separation_penalty",
            "boundary_penalty",
            "robot_exclusion_penalty",
            "plate_exclusion_penalty",
            "max_pick_distance_violation",
        )
    )
    return bool(geometry_ok and design_clearance_ok and physical_ok)


def physical_constraints_valid(debug: dict) -> bool:
    return all(
        float(debug.get(key, 0.0)) <= 1e-12
        for key in (
            "separation_penalty",
            "boundary_penalty",
            "robot_exclusion_penalty",
            "plate_exclusion_penalty",
            "max_pick_distance_violation",
        )
    )


def robust_result_rank_key(item, required_rate: float) -> Tuple:
    """Lexicographic reliability-first ordering for robust candidates."""
    robust_fitness, _, debug = item
    physical_rate = float(debug.get("robust_physical_valid_rate", 0.0))
    component_rate = float(debug.get(
        "robust_min_physical_component_valid_rate", physical_rate))
    intent_rate = float(debug.get("robust_intent_valid_rate", 0.0))
    combined_rate = min(component_rate, intent_rate)
    meets_requirement = (
        component_rate >= required_rate and intent_rate >= required_rate
    )
    return (
        int(meets_requirement),
        combined_rate,
        intent_rate,
        component_rate,
        physical_rate,
        float(debug.get("robust_lower_tail_cvar", -float("inf"))),
        float(robust_fitness),
    )


def robust_layout_score(positions: np.ndarray,
                        initial_positions: np.ndarray,
                        nominal_fitness: float,
                        score_fn,
                        perturbations: np.ndarray,
                        scenario_starts: np.ndarray,
                        scenario_goals: np.ndarray,
                        args) -> Tuple[float, dict]:
    """Score lower-tail performance and chance-constraint reliability."""
    scenario_fitness = []
    combined_valid = []
    physical_valid = []
    physical_component_valid = {
        "separation": [],
        "boundary": [],
        "robot_exclusion": [],
        "plate_exclusion": [],
        "reach": [],
    }
    primary_indices = primary_goal_indices_from_args(args, len(positions))
    confusion_pairs = confusion_pair_indices_from_args(args, len(positions))
    goal_intent_valid = {index: [] for index in primary_indices}
    goal_angle_valid = {index: [] for index in primary_indices}
    goal_corridor_valid = {index: [] for index in primary_indices}
    angles = []
    corridors = []
    for perturbation, scenario_start, scenario_goal in zip(
            perturbations, scenario_starts, scenario_goals):
        scenario_positions = positions + perturbation
        fit, debug = score_fn(
            scenario_positions,
            initial_positions=initial_positions,
        )
        scenario_fitness.append(float(fit))
        scenario_geometry = robust_approach_geometry(
            scenario_positions,
            [scenario_start],
            args.min_start_angle_deg,
            args.min_corridor_clearance_m,
            primary_indices,
            confusion_pairs,
            args.min_confusion_pair_angle_deg,
        )
        angle = float(
            scenario_geometry["per_goal_min_start_angle_deg"][scenario_goal])
        corridor = float(
            scenario_geometry["per_goal_min_corridor_clearance_m"][scenario_goal])
        angles.append(angle)
        corridors.append(corridor)
        angle_ok = angle >= float(args.min_start_angle_deg)
        corridor_ok = corridor >= float(args.min_corridor_clearance_m)
        relevant_confusion_angles = [
            float(scenario_geometry["confusion_pair_angles_deg"][
                "{}:{}".format(i, j)])
            for i, j in confusion_pairs if int(scenario_goal) in (i, j)
        ]
        confusion_pair_ok = (
            not relevant_confusion_angles
            or min(relevant_confusion_angles)
            >= float(args.min_confusion_pair_angle_deg)
        )
        intent_ok = bool(angle_ok and corridor_ok and confusion_pair_ok)
        physical_ok = physical_constraints_valid(debug)
        component_ok = {
            "separation": float(debug.get("separation_penalty", 0.0)) <= 1e-12,
            "boundary": float(debug.get("boundary_penalty", 0.0)) <= 1e-12,
            "robot_exclusion": (
                float(debug.get("robot_exclusion_penalty", 0.0)) <= 1e-12),
            "plate_exclusion": (
                float(debug.get("plate_exclusion_penalty", 0.0)) <= 1e-12),
            "reach": (
                float(debug.get("max_pick_distance_violation", 0.0)) <= 1e-12),
        }
        for name, value in component_ok.items():
            physical_component_valid[name].append(bool(value))
        combined_valid.append(bool(intent_ok and physical_ok))
        physical_valid.append(bool(physical_ok))
        goal_intent_valid[int(scenario_goal)].append(intent_ok)
        goal_angle_valid[int(scenario_goal)].append(bool(angle_ok))
        goal_corridor_valid[int(scenario_goal)].append(bool(corridor_ok))

    cvar = _lower_tail_cvar(scenario_fitness, args.robust_cvar_alpha)
    overall_valid_rate = (
        float(np.mean(combined_valid)) if combined_valid else 1.0)
    physical_valid_rate = (
        float(np.mean(physical_valid)) if physical_valid else 1.0)
    physical_component_valid_rates = {
        name: float(np.mean(values)) if values else 1.0
        for name, values in physical_component_valid.items()
    }
    min_physical_component_valid_rate = min(
        physical_component_valid_rates.values()
    ) if physical_component_valid_rates else 1.0
    per_goal_intent_valid_rate = {
        str(index): float(np.mean(values)) if values else 0.0
        for index, values in goal_intent_valid.items()
    }
    per_goal_angle_valid_rate = {
        str(index): float(np.mean(values)) if values else 0.0
        for index, values in goal_angle_valid.items()
    }
    per_goal_corridor_valid_rate = {
        str(index): float(np.mean(values)) if values else 0.0
        for index, values in goal_corridor_valid.items()
    }
    intent_valid_rate = (
        min(per_goal_intent_valid_rate.values())
        if per_goal_intent_valid_rate else 1.0)
    valid_rate = min(min_physical_component_valid_rate, intent_valid_rate)
    chance_shortfall = max(
        0.0,
        float(args.robust_required_valid_rate) - valid_rate,
    )
    robust_fitness = (
        (1.0 - float(args.robust_cvar_weight)) * float(nominal_fitness)
        + float(args.robust_cvar_weight) * cvar
    )
    penalized_fitness = (
        robust_fitness
        - float(args.robust_chance_penalty_weight) * chance_shortfall ** 2
    )
    nominal_debug = score_fn(
        positions,
        initial_positions=initial_positions,
    )[1]
    nominal_debug.update({
        "nominal_fitness": float(nominal_fitness),
        "robust_fitness": float(robust_fitness),
        "robust_penalized_fitness": float(penalized_fitness),
        "robust_scenario_count": int(len(scenario_fitness)),
        "robust_lower_tail_cvar": float(cvar),
        "robust_cvar_alpha": float(args.robust_cvar_alpha),
        "robust_valid_rate": valid_rate,
        "robust_overall_valid_rate": overall_valid_rate,
        "robust_physical_valid_rate": physical_valid_rate,
        "robust_physical_component_valid_rates": (
            physical_component_valid_rates),
        "robust_min_physical_component_valid_rate": (
            min_physical_component_valid_rate),
        "robust_intent_valid_rate": intent_valid_rate,
        "robust_per_goal_valid_rate": per_goal_intent_valid_rate,
        "robust_per_goal_intent_valid_rate": per_goal_intent_valid_rate,
        "robust_per_goal_angle_valid_rate": per_goal_angle_valid_rate,
        "robust_per_goal_corridor_valid_rate": per_goal_corridor_valid_rate,
        "robust_required_valid_rate": float(args.robust_required_valid_rate),
        "robust_chance_shortfall": chance_shortfall,
        "robust_angle_p05_deg": float(np.quantile(angles, 0.05)),
        "robust_corridor_p05_m": float(np.quantile(corridors, 0.05)),
        "robust_scenario_fitness_mean": float(np.mean(scenario_fitness)),
        "robust_scenario_fitness_min": float(np.min(scenario_fitness)),
    })
    return float(robust_fitness), nominal_debug


def closed_loop_layout_loss(positions: np.ndarray,
                            radii: np.ndarray,
                            args) -> Tuple[float, dict]:
    """Evaluate a layout with the same simplified closed-loop POMDP model."""
    from evaluate_pomdp_layout import simulate_rollout

    rollout_args = SimpleNamespace(
        start_x=float(args.start_x),
        start_y=float(args.start_y),
        start_region_radius_m=float(args.start_region_radius_m),
        max_duration_sec=float(args.closed_loop_max_duration_sec),
        evidence_interval_sec=0.20,
        max_linear_mps=0.010,
        action_step_m=0.025,
        goal_tolerance_m=0.005,
        crossing_clearance_m=0.015,
        user_direction_noise_rad=float(args.closed_loop_user_direction_noise_rad),
        user_input_pause_probability=float(args.closed_loop_user_pause_probability),
        rationality=28.0,
        temperature=1.0,
        lapse_probability=0.05,
        likelihood_floor=0.0001,
        belief_stickiness=1.0,
        observation_action_directions=16,
        confidence_threshold=0.48,
        confidence_margin_threshold=0.20,
        qmdp_action_directions=8,
        qmdp_distance_weight=1.0,
        qmdp_effort_weight=0.05,
        qmdp_user_deviation_weight=0.25,
        execution_policy="qmdp",
    )
    rng = np.random.default_rng(int(args.closed_loop_seed))
    per_goal = []
    for true_index in range(len(positions)):
        goal_rollouts = []
        for _ in range(int(args.closed_loop_rollouts_per_goal)):
            rollout_positions = positions.copy()
            perturbation = rng.normal(
                0.0,
                float(args.robust_placement_sigma_m),
                size=rollout_positions.shape,
            )
            max_error = float(args.robust_placement_max_m)
            if max_error > 0.0:
                norms = np.linalg.norm(perturbation, axis=1, keepdims=True)
                perturbation *= np.minimum(
                    1.0, max_error / np.maximum(norms, 1e-12))
            rollout_positions += perturbation
            result = simulate_rollout(
                true_index, rollout_positions, radii, rng, rollout_args)
            result["final_match"] = result["final_top_index"] == true_index
            goal_rollouts.append(result)
        per_goal.append(goal_rollouts)

    flat = [item for goal in per_goal for item in goal]
    goal_p90 = [
        float(np.quantile([item["first_correct_sec"] for item in goal], 0.90))
        for goal in per_goal
    ]
    mean_false = float(np.mean([item["false_confident_rate"] for item in flat]))
    mean_switches = float(np.mean([item["intent_switch_count"] for item in flat]))
    mean_crossings = float(np.mean([item["non_target_crossing_count"] for item in flat]))
    mean_path_excess = float(np.mean([item["path_excess_ratio"] for item in flat]))
    reach_rate = float(np.mean([item["reached"] for item in flat]))
    final_match_rate = float(np.mean([item["final_match"] for item in flat]))
    loss = (
        float(max(goal_p90))
        + 5.0 * mean_false
        + 0.5 * mean_switches
        + 2.0 * mean_crossings
        + 2.0 * mean_path_excess
        + 30.0 * (1.0 - reach_rate)
        + 30.0 * (1.0 - final_match_rate)
    )
    return loss, {
        "closed_loop_loss": loss,
        "closed_loop_worst_goal_p90_first_correct_sec": float(max(goal_p90)),
        "closed_loop_per_goal_p90_first_correct_sec": goal_p90,
        "closed_loop_mean_false_confident_rate": mean_false,
        "closed_loop_mean_intent_switch_count": mean_switches,
        "closed_loop_mean_non_target_crossing_count": mean_crossings,
        "closed_loop_mean_path_excess_ratio": mean_path_excess,
        "closed_loop_reach_rate": reach_rate,
        "closed_loop_final_match_rate": final_match_rate,
        "closed_loop_rollouts_per_goal": int(args.closed_loop_rollouts_per_goal),
    }


def draw_layout_axis(ax,
                     candidates: List[Candidate],
                     positions: np.ndarray,
                     args,
                     title: str,
                     score: float,
                     debug: dict) -> None:
    names = [c.object_name for c in candidates]
    radii = [c.radius_m for c in candidates]
    colors = plt.get_cmap("tab10")
    table = patches.Rectangle(
        (args.x_min, args.y_min),
        args.x_max - args.x_min,
        args.y_max - args.y_min,
        fill=False,
        linestyle="--",
        linewidth=1.4,
        edgecolor="#555555")
    ax.add_patch(table)
    for i, xy in enumerate(positions):
        circle = patches.Circle(
            xy, radii[i], facecolor=colors(i % 10),
            edgecolor="#222222", alpha=0.65, linewidth=1.2)
        ax.add_patch(circle)
        ax.text(float(xy[0]), float(xy[1]), names[i],
                ha="center", va="center", fontsize=8)
    ax.plot(args.start_x, args.start_y, marker="^", color="red",
            markersize=9, label="task start")
    if args.start_region_radius_m > 0.0:
        ax.add_patch(patches.Circle(
            (args.start_x, args.start_y), args.start_region_radius_m,
            fill=False, linestyle=":", linewidth=1.5,
            edgecolor="red", label="EE start region"))
    if args.scan_start_x is not None and args.scan_start_y is not None:
        scan_xy = np.array([args.scan_start_x, args.scan_start_y], dtype=np.float64)
        task_xy = np.array([args.start_x, args.start_y], dtype=np.float64)
        if float(np.linalg.norm(scan_xy - task_xy)) > 1e-4:
            ax.plot(
                args.scan_start_x,
                args.scan_start_y,
                marker="^",
                color="#777777",
                markersize=8,
                label="scan/home",
            )
    ax.plot(args.plate_x, args.plate_y, marker="*", color="black",
            markersize=10, label="plate")
    if args.plate_radius_m > 0.0:
        ax.add_patch(patches.Circle(
            (args.plate_x, args.plate_y), args.plate_radius_m,
            facecolor="#BBBBBB", edgecolor="black", alpha=0.18,
            linewidth=1.2))
    raw = float(debug.get("raw_objective", score))
    physical = debug.get("robust_physical_valid_rate")
    intent = debug.get("robust_intent_valid_rate")
    if physical is not None and intent is not None:
        subtitle = (
            f"raw={raw:+.3f} | fitness={score:+.3f} | "
            f"physical={float(physical):.2f} | intent={float(intent):.2f}"
        )
    else:
        subtitle = f"raw={raw:+.3f} | fitness={score:+.3f}"
    ax.set_title(f"{title} | {subtitle}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)


def plot_layout(candidates: List[Candidate],
                initial: np.ndarray,
                optimized: np.ndarray,
                output_path: str,
                args,
                initial_score: float,
                optimized_score: float,
                initial_debug: dict,
                optimized_debug: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, title, positions, score, debug in (
            (axes[0], "Initial", initial, initial_score, initial_debug),
            (axes[1], "Optimized", optimized, optimized_score, optimized_debug)):
        draw_layout_axis(
            ax, candidates, positions, args, title, score, debug)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_evaluated_layout(candidates: List[Candidate],
                          positions: np.ndarray,
                          output_path: str,
                          args,
                          score: float,
                          debug: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    draw_layout_axis(
        ax, candidates, positions, args, "Evaluated layout", score, debug)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-layout-only", action="store_true",
        help="Evaluate the loaded layout without generating or optimizing candidates.")
    parser.add_argument(
        "--evaluate-closed-loop", action="store_true",
        help="In evaluation-only mode, also run the configured closed-loop rollouts.")
    parser.add_argument("--candidate-metadata-yaml", default=DEFAULT_METADATA)
    parser.add_argument("--manual-label-yaml", default=DEFAULT_LABELS)
    parser.add_argument(
        "--initial-layout-json",
        default="",
        help="Optional complete layout JSON used instead of manual-label center positions.",
    )
    parser.add_argument(
        "--initial-layout-key",
        default="initial_positions",
        choices=["initial_positions", "optimized_positions"],
    )
    parser.add_argument("--candidate-ids", default="30,31,32,33,34,35,36")
    parser.add_argument(
        "--primary-goal-ids", default="",
        help="Task goals optimized against all candidates; empty treats every candidate as primary.")
    parser.add_argument("--objective", default="trajectory_margin",
                        choices=["trajectory_margin", "direction_separability"])
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--archive-bins", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--x-min", type=float, default=0.25)
    parser.add_argument("--x-max", type=float, default=0.85)
    parser.add_argument("--y-min", type=float, default=-0.32)
    parser.add_argument("--y-max", type=float, default=0.40)
    parser.add_argument("--start-x", type=float, default=0.40)
    parser.add_argument("--start-y", type=float, default=-0.30)
    parser.add_argument("--start-region-radius-m", type=float, default=0.0)
    parser.add_argument("--start-region-samples", type=int, default=0)
    parser.add_argument(
        "--nominal-start-angle-deg", type=float, default=0.0,
        help="Stricter nominal design angle; perturbed scenarios use --min-start-angle-deg.")
    parser.add_argument("--scan-start-x", type=float, default=0.452)
    parser.add_argument("--scan-start-y", type=float, default=0.160)
    parser.add_argument("--plate-x", type=float, default=0.40)
    parser.add_argument("--plate-y", type=float, default=-0.30)
    parser.add_argument("--plate-radius-m", type=float, default=0.0)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument(
        "--nominal-placement-buffer-m", type=float, default=0.0,
        help="Nominal reserve added at bounds/exclusions and removed from reach.")
    parser.add_argument(
        "--extra-starts", default="",
        help="Additional start states as 'x,y;x,y'. Use plate area for repeated pick/place tasks.",
    )
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--step-size", type=float, default=0.01)
    parser.add_argument(
        "--trajectory-horizon-mode",
        default="fixed",
        choices=["fixed", "distance"],
        help="'distance' matches Yishiuan's 2D trajectory-margin horizon more closely.",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--sigma-u", type=float, default=0.03)
    parser.add_argument("--dt", type=float, default=0.20)
    parser.add_argument("--direction-sigma", type=float, default=0.10)
    parser.add_argument(
        "--start-jitter-m", type=float, default=0.0,
        help="Evaluate additional task starts around --start-x/y for robust layouts.",
    )
    parser.add_argument(
        "--local-search", action="store_true",
        help="Sample candidate layouts around the initial manual-label layout.",
    )
    parser.add_argument("--proposal-sigma-m", type=float, default=0.08)
    parser.add_argument(
        "--continuous-projection-samples", type=int, default=0,
        help=(
            "Number of globally seeded layouts projected onto physical "
            "constraints with SLSQP before intent-separability scoring."
        ),
    )
    parser.add_argument("--continuous-projection-maxiter", type=int, default=300)
    parser.add_argument("--continuous-projection-ftol", type=float, default=1e-9)
    parser.add_argument(
        "--continuous-projection-single-stage", action="store_true",
        help=(
            "Solve physical and intent-geometry constraints together. The "
            "default uses a physical projection followed by geometry projection."
        ),
    )
    parser.add_argument(
        "--continuous-projection-continuation-steps", type=int, default=3,
        help=(
            "Number of progressive intent-geometry stages after physical "
            "projection. Larger values improve convergence for tight layouts."
        ),
    )
    parser.add_argument(
        "--margin-refinement-samples", type=int, default=0,
        help="Feasible-elite mutation steps that maximize robust geometry margins.")
    parser.add_argument(
        "--margin-refinement-elites", type=int, default=20)
    parser.add_argument(
        "--margin-refinement-sigma-m", type=float, default=0.02)
    parser.add_argument(
        "--max-displacement-m", type=float, default=0.0,
        help=(
            "Maximum displacement of each object from the input layout. It is "
            "a hard constraint for continuous projection and a local-search "
            "radius otherwise; <=0 disables."
        ),
    )
    parser.add_argument("--displacement-weight", type=float, default=0.0)
    parser.add_argument("--max-displacement-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--clearance-m", type=float, default=0.03)
    parser.add_argument(
        "--nominal-surface-clearance-m", type=float, default=0.0,
        help=(
            "Hard design clearance for the nominal layout. Perturbed robust "
            "scenarios continue to use --clearance-m, allowing explicit "
            "placement-error reserve; <=0 uses --clearance-m."
        ),
    )
    parser.add_argument("--edge-margin-m", type=float, default=0.04)
    parser.add_argument("--robot-exclusion-radius-m", type=float, default=0.10)
    parser.add_argument("--separation-penalty-weight", type=float, default=1000.0)
    parser.add_argument(
        "--angle-margin-reward-weight", type=float, default=0.0,
        help="Reward normalized worst-case angular slack above the minimum.")
    parser.add_argument(
        "--corridor-margin-reward-weight", type=float, default=0.0,
        help="Reward normalized worst-case corridor slack above the minimum.")
    parser.add_argument(
        "--separation-margin-reward-weight", type=float, default=0.0,
        help="Reward normalized surface-clearance slack above --clearance-m.")
    parser.add_argument("--boundary-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--robot-exclusion-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--plate-exclusion-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--max-pick-distance-m", type=float, default=0.0)
    parser.add_argument("--max-pick-distance-penalty-weight", type=float, default=1000.0)
    parser.add_argument(
        "--min-start-angle-deg", type=float, default=0.0,
        help="Minimum pairwise goal-ray angle over every sampled task start.")
    parser.add_argument(
        "--confusion-pairs", default="",
        help=(
            "Comma-separated candidate-ID pairs observed to be confused, for "
            "example 33:35. These pairs may use a stricter angular constraint."
        ),
    )
    parser.add_argument(
        "--min-confusion-pair-angle-deg", type=float, default=0.0,
        help="Physical minimum start-ray angle for --confusion-pairs.",
    )
    parser.add_argument(
        "--nominal-confusion-pair-angle-deg", type=float, default=0.0,
        help=(
            "Stricter nominal start-ray angle for --confusion-pairs; perturbed "
            "scenarios use --min-confusion-pair-angle-deg."
        ),
    )
    parser.add_argument(
        "--angular-separation-penalty-weight", type=float, default=10000.0)
    parser.add_argument(
        "--min-corridor-clearance-m", type=float, default=0.0,
        help="Minimum center clearance from each start-to-goal segment to other objects.")
    parser.add_argument(
        "--nominal-corridor-clearance-m", type=float, default=0.0,
        help=(
            "Stricter nominal corridor design clearance; perturbed scenarios "
            "use --min-corridor-clearance-m."
        ),
    )
    parser.add_argument(
        "--corridor-clearance-penalty-weight", type=float, default=10000.0)
    parser.add_argument(
        "--uniform-object-radius-m", type=float, default=0.0,
        help="Override all candidate radii; <=0 keeps measured/metadata radii.")
    parser.add_argument(
        "--object-radii-m", default="",
        help=("Comma-separated radii in --candidate-ids order. Overrides "
              "measured/layout radii and supports nonuniform canonical footprints."))
    parser.add_argument("--task-cost-weight", type=float, default=0.0)
    parser.add_argument("--max-task-cost-weight", type=float, default=0.0)
    parser.add_argument(
        "--robust-placement-samples", type=int, default=0,
        help="Placement-error scenarios used to robustly rerank nominal top layouts.")
    parser.add_argument(
        "--robust-placement-sigma-m", type=float, default=0.010,
        help="Per-object isotropic placement error standard deviation.")
    parser.add_argument(
        "--robust-placement-max-m", type=float, default=0.025,
        help="Maximum radial error in a sampled placement scenario; <=0 disables clipping.")
    parser.add_argument(
        "--robust-rerank-top-k", type=int, default=100,
        help="Number of nominally best layouts evaluated under placement uncertainty.")
    parser.add_argument(
        "--robust-cvar-alpha", type=float, default=0.20,
        help="Fraction of worst scenario fitness values averaged for lower-tail CVaR.")
    parser.add_argument(
        "--robust-cvar-weight", type=float, default=0.80,
        help="Weight assigned to lower-tail CVaR versus nominal fitness.")
    parser.add_argument(
        "--robust-required-valid-rate", type=float, default=0.80,
        help="Required physical and worst-goal intent validity rate.")
    parser.add_argument(
        "--robust-min-samples-per-goal", type=int, default=5,
        help=(
            "Reject under-sampled robust evaluations. Use at least 10 per goal "
            "for reported experiments."
        ),
    )
    parser.add_argument(
        "--robust-chance-penalty-weight", type=float, default=1000000.0,
        help=(
            "Legacy diagnostic penalty used only for "
            "robust_penalized_fitness; candidate selection is lexicographic."
        ),
    )
    parser.add_argument(
        "--closed-loop-rerank-top-k", type=int, default=0,
        help="Final robust candidates reranked with closed-loop POMDP rollouts; 0 disables.")
    parser.add_argument(
        "--closed-loop-rollouts-per-goal", type=int, default=4)
    parser.add_argument(
        "--closed-loop-seed", type=int, default=9101)
    parser.add_argument(
        "--closed-loop-max-duration-sec", type=float, default=60.0)
    parser.add_argument(
        "--closed-loop-user-pause-probability", type=float, default=0.20)
    parser.add_argument(
        "--closed-loop-user-direction-noise-rad", type=float, default=0.15)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-png", default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.closed_loop_rerank_top_k > 0 and args.robust_placement_samples <= 0:
        raise ValueError(
            "--closed-loop-rerank-top-k requires --robust-placement-samples > 0")
    candidate_ids = [x.strip() for x in args.candidate_ids.split(",") if x.strip()]
    candidates = load_candidates(
        args.candidate_metadata_yaml, args.manual_label_yaml, candidate_ids)
    confusion_pairs = confusion_pair_indices_from_args(args, len(candidates))
    if (
        max(
            float(args.min_confusion_pair_angle_deg),
            float(args.nominal_confusion_pair_angle_deg),
        ) > 0.0
        and not confusion_pairs
    ):
        raise ValueError(
            "A confusion-pair angle threshold requires --confusion-pairs")
    primary_goal_count = len(primary_goal_indices_from_args(args, len(candidates)))
    minimum_robust_samples = (
        max(0, int(args.robust_min_samples_per_goal)) * primary_goal_count)
    if (
        args.robust_placement_samples > 0
        and args.robust_placement_samples < minimum_robust_samples
    ):
        raise ValueError(
            "--robust-placement-samples must be at least "
            f"{minimum_robust_samples} for {primary_goal_count} primary goals "
            f"and --robust-min-samples-per-goal="
            f"{args.robust_min_samples_per_goal}"
        )
    initial = np.vstack([c.initial_xy for c in candidates]).astype(np.float64)
    radii = np.array([c.radius_m for c in candidates], dtype=np.float64)
    if args.initial_layout_json:
        initial, layout_radii = load_positions_from_layout_json(
            args.initial_layout_json,
            args.initial_layout_key,
            candidates,
        )
        if layout_radii is not None:
            radii = layout_radii
    if args.uniform_object_radius_m > 0.0:
        radii = np.full(len(candidates), float(args.uniform_object_radius_m), dtype=np.float64)
        for candidate in candidates:
            candidate.radius_m = float(args.uniform_object_radius_m)
    if str(args.object_radii_m).strip():
        explicit_radii = np.asarray(
            [float(value.strip()) for value in str(args.object_radii_m).split(",") if value.strip()],
            dtype=np.float64,
        )
        if len(explicit_radii) != len(candidates):
            raise RuntimeError(
                "--object-radii-m must provide {} values, got {}".format(
                    len(candidates), len(explicit_radii)))
        if np.any(explicit_radii <= 0.0):
            raise RuntimeError("--object-radii-m values must be positive")
        radii = explicit_radii
        for candidate, radius in zip(candidates, radii):
            candidate.radius_m = float(radius)
    score_fn = make_score_fn(args, radii)
    initial_fit, initial_debug = score_fn(initial, initial_positions=initial)
    if args.robust_placement_samples > 0:
        initial_rng = np.random.default_rng(int(args.seed) + 1000003)
        initial_perturbations = sample_layout_perturbations(
            initial_rng,
            int(args.robust_placement_samples),
            len(initial),
            float(args.robust_placement_sigma_m),
            float(args.robust_placement_max_m),
        )
        initial_scenario_starts = sample_robust_starts(
            initial_rng,
            int(args.robust_placement_samples),
            np.array([args.start_x, args.start_y], dtype=np.float64),
            float(args.start_region_radius_m),
        )
        initial_scenario_goals = sample_robust_goals(
            initial_rng,
            int(args.robust_placement_samples),
            primary_goal_indices_from_args(args, len(initial)),
        )
        initial_fit, initial_debug = robust_layout_score(
            initial,
            initial,
            initial_fit,
            score_fn,
            initial_perturbations,
            initial_scenario_starts,
            initial_scenario_goals,
            args,
        )
    if args.evaluate_layout_only:
        if args.evaluate_closed_loop:
            _, closed_loop_debug = closed_loop_layout_loss(initial, radii, args)
            initial_debug.update(closed_loop_debug)
        evaluation_payload = {
            "mode": "evaluate_layout_only",
            "method": "pomdp_layout_evaluation",
            "objective": args.objective,
            "seed": int(args.seed),
            "layout_json": str(args.initial_layout_json),
            "layout_key": str(args.initial_layout_key),
            "candidate_ids": [c.candidate_id for c in candidates],
            "primary_goal_ids": [
                value.strip()
                for value in args.primary_goal_ids.split(",") if value.strip()
            ],
            "object_names": [c.object_name for c in candidates],
            "radii_m": [float(value) for value in radii],
            "positions": {
                candidate.candidate_id: {
                    "object_name": candidate.object_name,
                    "xy": [float(value) for value in initial[index]],
                }
                for index, candidate in enumerate(candidates)
            },
            "fitness": float(initial_fit),
            "metrics": initial_debug,
            "evaluation": {
                "start_xy": [float(args.start_x), float(args.start_y)],
                "start_region_radius_m": float(args.start_region_radius_m),
                "start_region_samples": int(args.start_region_samples),
                "physical_surface_clearance_m": float(args.clearance_m),
                "physical_start_angle_deg": float(args.min_start_angle_deg),
                "physical_corridor_clearance_m": float(
                    args.min_corridor_clearance_m),
                "placement_samples": int(args.robust_placement_samples),
                "placement_sigma_m": float(args.robust_placement_sigma_m),
                "placement_max_m": float(args.robust_placement_max_m),
                "minimum_samples_per_goal": int(
                    args.robust_min_samples_per_goal),
                "required_valid_rate": float(args.robust_required_valid_rate),
                "closed_loop_enabled": bool(args.evaluate_closed_loop),
            },
        }
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(evaluation_payload, handle, indent=2)
        plot_evaluated_layout(
            candidates,
            initial,
            args.output_png,
            args,
            initial_fit,
            initial_debug,
        )
        print(json.dumps({
            "mode": "evaluate_layout_only",
            "fitness": float(initial_fit),
            "physical_valid_rate": initial_debug.get(
                "robust_physical_valid_rate"),
            "minimum_physical_component_valid_rate": initial_debug.get(
                "robust_min_physical_component_valid_rate"),
            "intent_valid_rate": initial_debug.get(
                "robust_intent_valid_rate"),
            "closed_loop_enabled": bool(args.evaluate_closed_loop),
            "output_json": args.output_json,
            "output_png": args.output_png,
        }, indent=2))
        return 0
    optimized, best_fit, best_debug, history = optimize_map_elites_lite(initial, radii, args)

    payload = {
        "objective": args.objective,
        "method": (
            "continuous_robust_closed_loop"
            if args.continuous_projection_samples > 0
            and args.closed_loop_rerank_top_k > 0
            else "continuous_robust_rerank"
            if args.continuous_projection_samples > 0
            and args.robust_placement_samples > 0
            else "continuous_constrained"
            if args.continuous_projection_samples > 0
            else "map_elites_lite_robust_closed_loop"
            if args.closed_loop_rerank_top_k > 0
            else (
                "map_elites_lite_robust_rerank"
                if args.robust_placement_samples > 0
                else "map_elites_lite"
            )
        ),
        "seed": args.seed,
        "samples": args.samples,
        "local_search": bool(args.local_search),
        "proposal_sigma_m": float(args.proposal_sigma_m),
        "continuous_projection_samples": int(args.continuous_projection_samples),
        "continuous_projection_maxiter": int(args.continuous_projection_maxiter),
        "continuous_projection_ftol": float(args.continuous_projection_ftol),
        "continuous_projection_staged": not bool(
            args.continuous_projection_single_stage),
        "continuous_projection_continuation_steps": int(
            args.continuous_projection_continuation_steps),
        "margin_refinement_samples": int(args.margin_refinement_samples),
        "margin_refinement_elites": int(args.margin_refinement_elites),
        "margin_refinement_sigma_m": float(args.margin_refinement_sigma_m),
        "max_displacement_m": float(args.max_displacement_m),
        "initial_layout_json": str(args.initial_layout_json),
        "initial_layout_key": str(args.initial_layout_key),
        "start_jitter_m": float(args.start_jitter_m),
        "start_region_radius_m": float(args.start_region_radius_m),
        "start_region_samples": int(args.start_region_samples),
        "nominal_start_angle_deg": max(
            float(args.min_start_angle_deg), float(args.nominal_start_angle_deg)),
        "confusion_pairs": str(args.confusion_pairs),
        "min_confusion_pair_angle_deg": float(
            args.min_confusion_pair_angle_deg),
        "nominal_confusion_pair_angle_deg": max(
            float(args.min_confusion_pair_angle_deg),
            float(args.nominal_confusion_pair_angle_deg),
        ),
        "plate_radius_m": float(args.plate_radius_m),
        "plate_clearance_m": float(args.plate_clearance_m),
        "nominal_placement_buffer_m": float(args.nominal_placement_buffer_m),
        "clearance_m": float(args.clearance_m),
        "nominal_surface_clearance_m": max(
            float(args.clearance_m),
            float(args.nominal_surface_clearance_m),
        ),
        "max_pick_distance_m": float(args.max_pick_distance_m),
        "min_start_angle_deg": float(args.min_start_angle_deg),
        "angular_separation_penalty_weight": float(
            args.angular_separation_penalty_weight),
        "min_corridor_clearance_m": float(args.min_corridor_clearance_m),
        "nominal_corridor_clearance_m": max(
            float(args.min_corridor_clearance_m),
            float(args.nominal_corridor_clearance_m),
        ),
        "corridor_clearance_penalty_weight": float(
            args.corridor_clearance_penalty_weight),
        "angle_margin_reward_weight": float(args.angle_margin_reward_weight),
        "corridor_margin_reward_weight": float(args.corridor_margin_reward_weight),
        "separation_margin_reward_weight": float(args.separation_margin_reward_weight),
        "uniform_object_radius_m": float(args.uniform_object_radius_m),
        "initial_layout_used_as_proposal_center": bool(
            args.local_search or args.continuous_projection_samples > 0),
        "initial_layout_used_as_displacement_reference": bool(
            args.continuous_projection_samples > 0
            and args.max_displacement_m > 0.0),
        "trajectory_horizon_mode": str(args.trajectory_horizon_mode),
        "robustness": {
            "placement_samples": int(args.robust_placement_samples),
            "placement_sigma_m": float(args.robust_placement_sigma_m),
            "placement_max_m": float(args.robust_placement_max_m),
            "rerank_top_k": int(args.robust_rerank_top_k),
            "cvar_alpha": float(args.robust_cvar_alpha),
            "cvar_weight": float(args.robust_cvar_weight),
            "required_valid_rate": float(args.robust_required_valid_rate),
            "minimum_samples_per_goal": int(args.robust_min_samples_per_goal),
            "selection_order": [
                "meets_each_physical_component_and_intent_rate",
                "minimum_component_intent_rate",
                "intent_valid_rate",
                "minimum_physical_component_valid_rate",
                "physical_valid_rate",
                "lower_tail_cvar",
                "robust_fitness",
            ],
            "chance_penalty_weight": float(args.robust_chance_penalty_weight),
            "closed_loop_rerank_top_k": int(args.closed_loop_rerank_top_k),
            "closed_loop_rollouts_per_goal": int(args.closed_loop_rollouts_per_goal),
            "closed_loop_seed": int(args.closed_loop_seed),
            "closed_loop_max_duration_sec": float(args.closed_loop_max_duration_sec),
            "closed_loop_user_pause_probability": float(
                args.closed_loop_user_pause_probability),
            "closed_loop_user_direction_noise_rad": float(
                args.closed_loop_user_direction_noise_rad),
        },
        "candidate_ids": [c.candidate_id for c in candidates],
        "primary_goal_ids": [
            value.strip() for value in args.primary_goal_ids.split(",") if value.strip()
        ],
        "object_names": [c.object_name for c in candidates],
        "radii_m": [float(c.radius_m) for c in candidates],
        "bounds": {
            "x": [args.x_min, args.x_max],
            "y": [args.y_min, args.y_max],
        },
        "start_xy": [args.start_x, args.start_y],
        "scan_start_xy": [args.scan_start_x, args.scan_start_y],
        "plate_xy": [args.plate_x, args.plate_y],
        "initial_fitness": float(initial_fit),
        "initial_debug": initial_debug,
        "optimized_fitness": float(best_fit),
        "optimized_debug": best_debug,
        "improvement": float(best_fit - initial_fit),
        "initial_positions": {
            c.candidate_id: {
                "object_name": c.object_name,
                "xy": [float(v) for v in initial[i]],
            }
            for i, c in enumerate(candidates)
        },
        "optimized_positions": {
            c.candidate_id: {
                "object_name": c.object_name,
                "xy": [float(v) for v in optimized[i]],
            }
            for i, c in enumerate(candidates)
        },
        "history": history,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    plot_layout(candidates, initial, optimized, args.output_png, args,
                initial_fit, best_fit, initial_debug, best_debug)
    print(json.dumps({
        "objective": args.objective,
        "method": payload["method"],
        "initial_fitness": float(initial_fit),
        "optimized_fitness": float(best_fit),
        "improvement": float(best_fit - initial_fit),
        "output_json": args.output_json,
        "output_png": args.output_png,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
