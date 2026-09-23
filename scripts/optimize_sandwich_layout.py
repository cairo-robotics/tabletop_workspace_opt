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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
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
    sigma_inv = np.eye(2) / max(sigma * sigma, 1e-12)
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
        worst = float("inf")
        for j in range(n):
            if i == j:
                continue
            v = 0.0
            for ee in traj:
                delta = unit(positions[j] - ee) - unit(positions[i] - ee)
                v += float(delta @ sigma_inv @ delta)
            margin = 0.5 * v
            worst = min(worst, margin - z * math.sqrt(max(v, 1e-12)))
        per_goal.append(worst)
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


def layout_features(positions: np.ndarray, start_xy: np.ndarray) -> Tuple[float, float]:
    dists = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            dists.append(float(np.linalg.norm(positions[i] - positions[j])))
    mean_dist = float(np.mean(dists)) if dists else 0.0
    centroid_offset = float(np.linalg.norm(np.mean(positions, axis=0) - start_xy))
    return mean_dist, centroid_offset


def make_score_fn(args, radii: np.ndarray):
    start_xy = np.array([args.start_x, args.start_y], dtype=np.float64)
    plate_xy = np.array([args.plate_x, args.plate_y], dtype=np.float64)
    start_points = [start_xy]
    for item in str(args.extra_starts or "").split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bad --extra-starts item: {item}")
        start_points.append(np.array([float(parts[0]), float(parts[1])], dtype=np.float64))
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
            per_start.append({
                "start_xy": [float(start[0]), float(start[1])],
                "raw_objective": float(raw_i),
                "per_goal": [float(v) for v in per_goal_i],
            })
        raw = min(item["raw_objective"] for item in per_start)
        per_goal = min(per_start, key=lambda item: item["raw_objective"])["per_goal"]

        sep_pen = min_separation_penalty(positions, radii, args.clearance_m)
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
            for start in start_points:
                min_home_dist = args.robot_exclusion_radius_m + radius
                d_home = float(np.linalg.norm(xy - start))
                if d_home < min_home_dist:
                    robot_exclusion_cost += (min_home_dist - d_home) ** 2
        fitness = (
            raw
            - args.separation_penalty_weight * sep_pen
            - args.task_cost_weight * plate_cost
            - args.max_task_cost_weight * max_plate_cost
            - args.displacement_weight * displacement_cost
            - args.max_displacement_penalty_weight * displacement_violation
            - args.boundary_penalty_weight * boundary_cost
            - args.robot_exclusion_penalty_weight * robot_exclusion_cost
        )
        return fitness, {
            "raw_objective": raw,
            "per_goal": per_goal,
            "per_start": per_start,
            "separation_penalty": sep_pen,
            "mean_pick_to_plate_distance_m": plate_cost,
            "max_pick_to_plate_distance_m": max_plate_cost,
            "mean_displacement_from_initial_m": displacement_cost,
            "max_displacement_from_initial_m": max_displacement,
            "max_displacement_violation": displacement_violation,
            "boundary_penalty": boundary_cost,
            "robot_exclusion_penalty": robot_exclusion_cost,
        }
    return score


def sample_valid_layout(rng: np.random.Generator,
                        initial_positions: np.ndarray,
                        n: int,
                        radii: np.ndarray,
                        args) -> np.ndarray:
    best = None
    best_penalty = float("inf")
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
        pen = min_separation_penalty(pos, radii, args.clearance_m)
        for xy, radius in zip(pos, radii):
            for start in ([np.array([args.start_x, args.start_y], dtype=np.float64)] +
                          [np.array([float(p.split(",")[0]), float(p.split(",")[1])], dtype=np.float64)
                           for p in str(args.extra_starts or "").split(";") if p.strip()]):
                min_home_dist = args.robot_exclusion_radius_m + radius
                d_home = float(np.linalg.norm(xy - start))
                if d_home < min_home_dist:
                    pen += (min_home_dist - d_home) ** 2
        if pen < best_penalty:
            best = pos
            best_penalty = pen
        if pen <= 1e-12:
            return pos
    return best


def optimize_map_elites_lite(initial_positions: np.ndarray,
                             radii: np.ndarray,
                             args) -> Tuple[np.ndarray, float, dict, List[dict]]:
    rng = np.random.default_rng(args.seed)
    score_fn = make_score_fn(args, radii)
    archive = {}
    history = []

    candidates = [initial_positions.copy()]
    for _ in range(args.samples):
        candidates.append(sample_valid_layout(
            rng, initial_positions, len(initial_positions), radii, args))

    best_pos = None
    best_fit = -float("inf")
    best_debug = {}
    for idx, pos in enumerate(candidates):
        fit, debug = score_fn(pos, initial_positions=initial_positions)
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
    return best_pos, best_fit, best_debug, history


def plot_layout(candidates: List[Candidate],
                initial: np.ndarray,
                optimized: np.ndarray,
                output_path: str,
                args,
                initial_score: float,
                optimized_score: float,
                initial_debug: dict,
                optimized_debug: dict) -> None:
    names = [c.object_name for c in candidates]
    radii = [c.radius_m for c in candidates]
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, title, positions, score, debug in (
            (axes[0], "Initial", initial, initial_score, initial_debug),
            (axes[1], "Optimized", optimized, optimized_score, optimized_debug)):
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
        raw = float(debug.get("raw_objective", score))
        ax.set_title(f"{title} | raw={raw:+.3f} | fitness={score:+.3f}")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--scan-start-x", type=float, default=0.452)
    parser.add_argument("--scan-start-y", type=float, default=0.160)
    parser.add_argument("--plate-x", type=float, default=0.40)
    parser.add_argument("--plate-y", type=float, default=-0.30)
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
        "--max-displacement-m", type=float, default=0.0,
        help="Soft/hard local-search radius around each initial object; <=0 disables.",
    )
    parser.add_argument("--displacement-weight", type=float, default=0.0)
    parser.add_argument("--max-displacement-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--clearance-m", type=float, default=0.03)
    parser.add_argument("--edge-margin-m", type=float, default=0.04)
    parser.add_argument("--robot-exclusion-radius-m", type=float, default=0.10)
    parser.add_argument("--separation-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--boundary-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--robot-exclusion-penalty-weight", type=float, default=1000.0)
    parser.add_argument("--task-cost-weight", type=float, default=0.0)
    parser.add_argument("--max-task-cost-weight", type=float, default=0.0)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-png", default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main():
    args = parse_args()
    candidate_ids = [x.strip() for x in args.candidate_ids.split(",") if x.strip()]
    candidates = load_candidates(
        args.candidate_metadata_yaml, args.manual_label_yaml, candidate_ids)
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
    score_fn = make_score_fn(args, radii)
    initial_fit, initial_debug = score_fn(initial, initial_positions=initial)
    optimized, best_fit, best_debug, history = optimize_map_elites_lite(initial, radii, args)

    payload = {
        "objective": args.objective,
        "method": "map_elites_lite",
        "seed": args.seed,
        "samples": args.samples,
        "local_search": bool(args.local_search),
        "proposal_sigma_m": float(args.proposal_sigma_m),
        "max_displacement_m": float(args.max_displacement_m),
        "initial_layout_json": str(args.initial_layout_json),
        "initial_layout_key": str(args.initial_layout_key),
        "start_jitter_m": float(args.start_jitter_m),
        "trajectory_horizon_mode": str(args.trajectory_horizon_mode),
        "candidate_ids": [c.candidate_id for c in candidates],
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
        "method": "map_elites_lite",
        "initial_fitness": float(initial_fit),
        "optimized_fitness": float(best_fit),
        "improvement": float(best_fit - initial_fit),
        "output_json": args.output_json,
        "output_png": args.output_png,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
