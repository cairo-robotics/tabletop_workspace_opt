#!/usr/bin/env python3
"""Compare geometry, task-trajectory, and observer-aware layout descriptors."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_headless_sa_layouts import make_config
from run_cross_optimization_transfer_matrix import geometry_observability
from shared_autonomy.headless_virtual_user_sim import (
    KinematicBackend,
    TemplateUser,
    legacy_layout_to_headless,
)
from envopt.intent_separability import intent_separability_objective


DEFAULT_MANIFEST = ROOT / "results" / "environment_observability_layouts_v1" / "manifest.json"
DEFAULT_CLOSED_LOOP = ROOT / "results" / "cross_optimization_transfer_v2" / "development_episodes.csv"
DEFAULT_GRU = ROOT / "results" / "learned_intent_decoder_v1" / "geometry_transfer" / "layout_metrics.csv"
DEFAULT_OUTPUT = ROOT / "results" / "task_geometry_descriptor_transfer_v1"
START_OFFSETS_M = ((0.0, 0.0), (0.02, 0.0), (-0.02, 0.0), (0.0, 0.02), (0.0, -0.02))


def load_layouts(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    rows = []
    for index, item in enumerate(manifest["layouts"]):
        path = (manifest_path.parent / item["file"]).resolve()
        payload = json.loads(path.read_text())
        layout = legacy_layout_to_headless(payload, "initial_positions")
        layout["layout_id"] = str(item["layout_id"])
        rows.append({"layout_id": str(item["layout_id"]), "layout": layout,
                     "path": str(path), "manifest_index": index})
    return rows


def trajectory_feature(layout, target_index, start_offset, seed, config, steps):
    local = copy.deepcopy(layout)
    nominal = np.asarray(local["start_pose"][:2], dtype=float)
    requested = nominal + np.asarray(start_offset, dtype=float)
    local["start_pose"][:2] = requested.tolist()
    rng = np.random.default_rng(int(seed))
    backend = KinematicBackend(local, config, rng)
    user = TemplateUser(None, rng, config)
    actual_start = backend.state.copy()
    user.reset(actual_start)
    target = backend.pregrasp_xy[int(target_index)]
    features = []
    for step in range(int(steps)):
        before = backend.state.copy()
        velocity = user.intent_velocity(before, target, step * config.dt)
        backend.apply_velocity(velocity)
        displacement = backend.state - before
        # Fixed physical normalization; no downstream outcome is used.
        features.extend(((before - actual_start) / 0.10).tolist())
        features.extend((velocity / max(config.user_speed_mps, 1e-9)).tolist())
        features.extend((displacement / max(config.user_speed_mps * config.dt, 1e-9)).tolist())
    return np.asarray(features, dtype=np.float64)


def multiscale_mmd2(first, second, scales=(0.5, 1.0, 2.0)):
    first, second = np.asarray(first), np.asarray(second)
    xx = np.mean((first[:, None, :] - first[None, :, :]) ** 2, axis=2)
    yy = np.mean((second[:, None, :] - second[None, :, :]) ** 2, axis=2)
    xy = np.mean((first[:, None, :] - second[None, :, :]) ** 2, axis=2)
    values = []
    for scale in scales:
        kxx = np.exp(-xx / (2.0 * scale * scale))
        kyy = np.exp(-yy / (2.0 * scale * scale))
        kxy = np.exp(-xy / (2.0 * scale * scale))
        values.append(float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean()))
    return float(np.mean(values))


def task_descriptor(layout, config, steps, rollouts, seed_base, cvar_alpha):
    object_count = len(layout["objects"])
    pair_values = []
    per_start = []
    for start_index, offset in enumerate(START_OFFSETS_M):
        samples = []
        for target_index in range(object_count):
            target_samples = []
            for repetition in range(int(rollouts)):
                # Paired user/noise realization across layouts.
                seed = int(seed_base + start_index * 100_000 + target_index * 1_000 + repetition)
                target_samples.append(trajectory_feature(
                    layout, target_index, offset, seed, config, steps))
            samples.append(np.stack(target_samples))
        start_pairs = []
        for first in range(object_count):
            for second in range(first + 1, object_count):
                value = multiscale_mmd2(samples[first], samples[second])
                pair_values.append(value)
                start_pairs.append(value)
        per_start.append(float(np.mean(start_pairs)))
    ordered = np.sort(np.asarray(pair_values, dtype=float))
    tail_count = max(1, int(math.ceil(float(cvar_alpha) * len(ordered))))
    return {
        "J_mmd_lower_cvar_mmd2": float(np.mean(ordered[:tail_count])),
        "J_mmd_mean_mmd2": float(np.mean(ordered)),
        "J_mmd_min_mmd2": float(np.min(ordered)),
        "J_mmd_start_std_mmd2": float(np.std(per_start, ddof=0)),
        "J_mmd_pair_start_count": int(len(ordered)),
    }


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def task_geometric_descriptor(layout, steps, step_m, cvar_alpha):
    """Task/start/trajectory-conditioned command separation without an observer."""
    goals = np.asarray([item["pregrasp_pose"][:2] for item in layout["objects"]], dtype=float)
    nominal = np.asarray(layout["start_pose"][:2], dtype=float)
    values = []
    per_start = []
    for offset in START_OFFSETS_M:
        start = nominal + np.asarray(offset, dtype=float)
        start_values = []
        for true_index, true_goal in enumerate(goals):
            state = start.copy()
            trajectory = []
            for _ in range(int(steps)):
                trajectory.append(state.copy())
                direction = unit(true_goal - state)
                remaining = float(np.linalg.norm(true_goal - state))
                state = state + direction * min(float(step_m), remaining)
            for alt_index, alt_goal in enumerate(goals):
                if alt_index == true_index:
                    continue
                separation = np.mean([
                    float(np.sum((unit(true_goal - state_t) - unit(alt_goal - state_t)) ** 2))
                    for state_t in trajectory
                ])
                values.append(separation)
                start_values.append(separation)
        per_start.append(float(np.mean(start_values)))
    ordered = np.sort(np.asarray(values, dtype=float))
    tail_count = max(1, int(math.ceil(float(cvar_alpha) * len(ordered))))
    return {
        "J_task_lower_cvar_command_sep": float(np.mean(ordered[:tail_count])),
        "J_task_mean_command_sep": float(np.mean(ordered)),
        "J_task_min_command_sep": float(np.min(ordered)),
        "J_task_start_std_command_sep": float(np.std(per_start, ddof=0)),
    }


def observer_descriptor(layout):
    positions = np.asarray([item["pregrasp_pose"][:2] for item in layout["objects"]], dtype=float)
    start = np.asarray(layout["start_pose"][:2], dtype=float)
    sigma_bar_inv = np.linalg.inv(0.1 * np.eye(2))
    score, per_goal = intent_separability_objective(
        positions, start, sigma_bar_inv, T=50, step_size=0.01, alpha=0.05)
    return float(score), float(np.mean(per_goal))


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_closed_loop(path):
    grouped = defaultdict(list)
    for row in read_csv(path):
        grouped[(row["layout_id"], row["policy"])].append(row)
    output = {}
    metrics = (
        "intent_correct", "grasp_success", "failure_capped_completion_sec",
        "first_correct_confident_sec_capped", "wrong_confident_fraction",
    )
    def numeric(value):
        text = str(value).strip().lower()
        if text in ("true", "yes"):
            return 1.0
        if text in ("false", "no"):
            return 0.0
        return float(value)
    for key, rows in grouped.items():
        output[key] = {
            metric: float(np.mean([numeric(row[metric]) for row in rows]))
            for metric in metrics
        }
    return output


def bootstrap_spearman(x, y, samples, seed):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    observed = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(int(seed))
    boot = []
    for _ in range(int(samples)):
        indices = rng.integers(0, len(x), size=len(x))
        if len(np.unique(x[indices])) < 2 or len(np.unique(y[indices])) < 2:
            continue
        value = float(spearmanr(x[indices], y[indices]).statistic)
        if np.isfinite(value):
            boot.append(value)
    return {
        "rho": observed,
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "n": int(len(x)),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--closed-loop", type=Path, default=DEFAULT_CLOSED_LOOP)
    parser.add_argument("--gru", type=Path, default=DEFAULT_GRU)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prefix-sec", type=float, default=1.5)
    parser.add_argument("--rollouts-per-goal-start", type=int, default=8)
    parser.add_argument("--descriptor-seed", type=int, default=202611180)
    parser.add_argument("--cvar-alpha", type=float, default=0.20)
    parser.add_argument("--bootstrap-samples", type=int, default=3000)
    parser.add_argument("--force-descriptors", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    descriptor_path = args.output_dir / "layout_descriptors.csv"
    if descriptor_path.exists() and not args.force_descriptors:
        descriptor_rows = read_csv(descriptor_path)
        for row in descriptor_rows:
            for key in tuple(row):
                if key not in ("layout_id", "layout_path"):
                    row[key] = float(row[key])
        print("reusing {} descriptors from {}".format(len(descriptor_rows), descriptor_path))
        if "J_task_lower_cvar_command_sep" not in descriptor_rows[0]:
            layouts_by_id = {item["layout_id"]: item for item in load_layouts(args.manifest.resolve())}
            task_step_m = 0.005
            task_steps = max(2, int(math.ceil(args.prefix_sec * 0.039 / task_step_m)))
            for row in descriptor_rows:
                row.update(task_geometric_descriptor(
                    layouts_by_id[row["layout_id"]]["layout"], task_steps,
                    task_step_m, args.cvar_alpha))
            write_csv(descriptor_path, descriptor_rows)
            print("added task-conditioned command-separation descriptors")
    else:
        layouts = load_layouts(args.manifest.resolve())
        config = make_config("realistic")
        steps = max(2, int(math.ceil(args.prefix_sec / config.dt)))
        descriptor_rows = []
        for index, item in enumerate(layouts):
            geometry = geometry_observability(item["layout"])
            j_sep, j_sep_mean = observer_descriptor(item["layout"])
            task = task_descriptor(
                item["layout"], config, steps, args.rollouts_per_goal_start,
                args.descriptor_seed, args.cvar_alpha)
            task_step_m = 0.005
            task_steps = max(2, int(math.ceil(args.prefix_sec * config.user_speed_mps / task_step_m)))
            task_geometry = task_geometric_descriptor(
                item["layout"], task_steps, task_step_m, args.cvar_alpha)
            descriptor_rows.append({
                "layout_id": item["layout_id"],
                "layout_path": item["path"],
                "J_obs_mean_nearest_angle_deg": geometry["mean_target_nearest_angle_deg"],
                "J_obs_min_pair_angle_deg": geometry["minimum_pairwise_start_angle_deg"],
                "J_sep_worst_slack": j_sep,
                "J_sep_mean_per_goal_slack": j_sep_mean,
                **task,
                **task_geometry,
            })
            print("descriptors {}/{} {}".format(index + 1, len(layouts), item["layout_id"]), flush=True)
        write_csv(descriptor_path, descriptor_rows)
    by_id = {row["layout_id"]: row for row in descriptor_rows}
    closed = aggregate_closed_loop(args.closed_loop.resolve())
    gru_rows = [row for row in read_csv(args.gru.resolve()) if row["layout_group"] == "heldout_random"]

    descriptor_keys = (
        "J_obs_mean_nearest_angle_deg",
        "J_task_lower_cvar_command_sep",
        "J_sep_worst_slack",
    )
    analyses = []
    for policy in ("bayesian", "pomdp"):
        ids = sorted({layout_id for layout_id, candidate_policy in closed
                      if candidate_policy == policy and layout_id in by_id})
        for metric in ("intent_correct", "first_correct_confident_sec_capped",
                       "wrong_confident_fraction", "failure_capped_completion_sec"):
            for descriptor in descriptor_keys:
                analyses.append({
                    "evaluation": "{}_{}".format(policy, metric),
                    "descriptor": descriptor,
                    **bootstrap_spearman(
                        [by_id[layout_id][descriptor] for layout_id in ids],
                        [closed[(layout_id, policy)][metric] for layout_id in ids],
                        args.bootstrap_samples,
                        args.descriptor_seed + len(analyses)),
                })
    gru_metrics = ("intent_correct_at_commit", "first_correct_confident_sec_capped",
                   "wrong_confident_time_sec")
    for metric in gru_metrics:
        valid = [row for row in gru_rows if row["layout_id"] in by_id]
        for descriptor in descriptor_keys:
            analyses.append({
                "evaluation": "gru_{}".format(metric),
                "descriptor": descriptor,
                **bootstrap_spearman(
                    [by_id[row["layout_id"]][descriptor] for row in valid],
                    [float(row[metric]) for row in valid],
                    args.bootstrap_samples,
                    args.descriptor_seed + len(analyses)),
            })

    write_csv(args.output_dir / "descriptor_correlations.csv", analyses)
    report = {
        "schema_version": 1,
        "hypothesis": "Task-conditioned trajectory distinguishability transfers across held-out decoders and assistance mechanisms.",
        "descriptor_contract": {
            "J_obs": "mean nearest goal-direction angle at the nominal start",
            "J_sep": "Yishiuan's original nominal-start observer-aware worst-case trajectory slack",
        "J_task": "lower-tail CVaR of multi-start, trajectory-integrated goal-conditioned command separation over active task goals",
        "J_mmd_ablation": "multi-start, pairwise multi-scale MMD over independently generated realistic-user trajectory prefixes",
            "J_task_outcome_free": True,
            "J_task_prefix_sec": args.prefix_sec,
            "J_task_rollouts_per_goal_start": args.rollouts_per_goal_start,
            "J_task_start_offsets_m": START_OFFSETS_M,
            "J_task_seed": args.descriptor_seed,
        },
        "layout_count": len(descriptor_rows),
        "correlations": analyses,
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(report, indent=2))

    # Compact transfer heatmap: columns are representative primary outcomes.
    selected = [
        "gru_intent_correct_at_commit",
        "gru_first_correct_confident_sec_capped",
        "bayesian_intent_correct",
        "bayesian_first_correct_confident_sec_capped",
        "pomdp_intent_correct",
        "pomdp_first_correct_confident_sec_capped",
    ]
    labels = ["GRU acc.", "GRU FCC", "MAP acc.", "MAP FCC", "QMDP acc.", "QMDP FCC"]
    matrix = np.full((3, len(selected)), np.nan)
    for row_index, descriptor in enumerate(descriptor_keys):
        for column, evaluation in enumerate(selected):
            match = next(row for row in analyses
                         if row["descriptor"] == descriptor and row["evaluation"] == evaluation)
            matrix[row_index, column] = match["rho"]
    fig, axis = plt.subplots(figsize=(8.4, 3.0))
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=25, ha="right")
    axis.set_yticks(range(3), labels=[r"$J_{obs}$", r"$J_{task}$", r"$J_{sep}$"])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, "{:+.2f}".format(matrix[row, column]),
                      ha="center", va="center", fontsize=9,
                      color="white" if abs(matrix[row, column]) > 0.55 else "black")
    axis.set_title("Descriptor transfer across held-out evaluation conditions")
    fig.colorbar(image, ax=axis, label=r"Spearman $\rho$", fraction=0.035, pad=0.03)
    fig.tight_layout()
    fig.savefig(args.output_dir / "descriptor_transfer_heatmap.png", dpi=240)
    fig.savefig(args.output_dir / "descriptor_transfer_heatmap.pdf")
    plt.close(fig)
    print(args.output_dir / "analysis.json")


if __name__ == "__main__":
    main()
