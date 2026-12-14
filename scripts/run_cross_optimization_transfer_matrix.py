#!/usr/bin/env python3
"""Select layouts on development seeds and evaluate cross-algorithm transfer.

The experiment separates layout selection from held-out evaluation.  A general
layout is selected using geometry alone.  Bayesian- and POMDP-specific layouts
are selected using their own closed-loop development performance.  All selected
layouts are then evaluated with identical held-out seeds under both algorithms.
"""

import argparse
import csv
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from shared_autonomy.headless_virtual_user_sim import (  # noqa: E402
    config_dict, legacy_layout_to_headless, simulate_episode,
)
from compare_headless_sa_layouts import make_config  # noqa: E402


POLICIES = ("bayesian", "pomdp")
METRICS = (
    "grasp_success", "intent_correct", "failure_capped_completion_sec",
    "first_correct_confident_sec_capped", "joystick_effort",
    "mean_control_conflict_deg", "wrong_confident_fraction",
)


def angle_deg(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    first /= max(float(np.linalg.norm(first)), 1e-12)
    second /= max(float(np.linalg.norm(second)), 1e-12)
    return math.degrees(math.acos(float(np.clip(np.dot(first, second), -1.0, 1.0))))


def geometry_observability(layout):
    """Algorithm-independent, maximin angular intent observability."""
    start = np.asarray(layout["start_pose"][:2], dtype=float)
    goals = np.asarray([item["pregrasp_pose"][:2] for item in layout["objects"]], dtype=float)
    directions = goals - start
    pair_angles = []
    nearest_by_goal = []
    for first in range(len(goals)):
        angles = []
        for second in range(len(goals)):
            if first == second:
                continue
            value = angle_deg(directions[first], directions[second])
            angles.append(value)
            if first < second:
                pair_angles.append(value)
        nearest_by_goal.append(min(angles))
    return {
        "minimum_pairwise_start_angle_deg": float(min(pair_angles)),
        "mean_target_nearest_angle_deg": float(np.mean(nearest_by_goal)),
        "target_nearest_angles_deg": [float(value) for value in nearest_by_goal],
    }


def episode_record(outcome, layout_id, layout_role, policy, target_index, repetition,
                   seed, max_episode_sec):
    outcome = dict(outcome)
    outcome.pop("log", None)
    outcome.update({
        "layout_id": layout_id,
        "layout_role": layout_role,
        "policy": policy,
        "target_index": int(target_index),
        "repetition": int(repetition),
        "evaluation_seed": int(seed),
        "failure_capped_completion_sec": (
            float(outcome["completion_time_sec"])
            if outcome["grasp_success"] else float(max_episode_sec)),
        "first_correct_confident_sec_capped": (
            float(outcome["first_correct_confident_sec"])
            if outcome["first_correct_confident_sec"] is not None
            else float(max_episode_sec)),
        "wrong_confident_fraction": float(outcome["wrong_confident_steps"]) / max(
            1, int(round(float(outcome["completion_time_sec"]) / 0.05))),
    })
    return outcome


def run_batch(task):
    layout_id, layout, layout_role, policy, repetitions, seed_base, config = task
    rows = []
    for target_index in range(len(layout["objects"])):
        for repetition in range(repetitions):
            seed = int(seed_base + target_index * 100000 + repetition)
            outcome = simulate_episode(layout, target_index, policy, seed, config, None)
            rows.append(episode_record(
                outcome, layout_id, layout_role, policy, target_index,
                repetition, seed, config.max_episode_sec))
    return rows


def summarize(rows):
    result = {"episodes": len(rows)}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        result[metric] = float(np.mean(values))
        result[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return result


def bootstrap_mean(values, rng, samples):
    values = np.asarray(values, dtype=float)
    estimates = np.asarray([
        np.mean(rng.choice(values, size=len(values), replace=True))
        for _ in range(samples)
    ])
    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
        "n": int(len(values)),
    }


def paired_role_delta(rows, role, baseline_role, policy, metric, rng, samples):
    selected = {
        (row["target_index"], row["repetition"]): row
        for row in rows if row["layout_role"] == role and row["policy"] == policy
    }
    baseline = {
        (row["target_index"], row["repetition"]): row
        for row in rows if row["layout_role"] == baseline_role and row["policy"] == policy
    }
    keys = sorted(set(selected) & set(baseline))
    deltas = [float(selected[key][metric]) - float(baseline[key][metric]) for key in keys]
    return bootstrap_mean(deltas, rng, samples)


def load_candidate_bank(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates = {}
    sources = {}
    for item in manifest["layouts"]:
        path = (manifest_path.parent / item["file"]).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        candidates[item["layout_id"]] = legacy_layout_to_headless(payload, "initial_positions")
        sources[item["layout_id"]] = str(path)
    return manifest, candidates, sources


def load_named_layout(specification):
    label, path, key = specification.split(":", 2)
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return label, legacy_layout_to_headless(payload, key), str(path)


def selection_key(summary):
    # Intent-centered lexicographic rule; no arbitrary weighted utility.
    return (
        summary["intent_correct"],
        -summary["first_correct_confident_sec_capped"],
        -summary["wrong_confident_fraction"],
        summary["grasp_success"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--naive-layout", required=True,
                        help="path:key")
    parser.add_argument("--current-layout", required=True,
                        help="path:key")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--development-repetitions", type=int, default=5)
    parser.add_argument("--evaluation-repetitions", type=int, default=30)
    parser.add_argument("--development-seed", type=int, default=2026110300)
    parser.add_argument("--evaluation-seed", type=int, default=2026120300)
    parser.add_argument("--noise-profile", default="realistic")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest, candidates, sources = load_candidate_bank(manifest_path)
    config = make_config(args.noise_profile)
    # This supplemental experiment tests a generic stochastic user, not replay
    # from one recorded person or an LLM/VLM trajectory library.
    config.template_direction_weight = 0.0
    config.template_perturb_scale = 0.0

    geometry = {layout_id: geometry_observability(layout)
                for layout_id, layout in candidates.items()}
    general_id = max(candidates, key=lambda layout_id: (
        geometry[layout_id]["mean_target_nearest_angle_deg"],
        geometry[layout_id]["minimum_pairwise_start_angle_deg"],
    ))

    development_tasks = [
        (layout_id, layout, "candidate", policy,
         args.development_repetitions, args.development_seed, config)
        for layout_id, layout in candidates.items() for policy in POLICIES
    ]
    with Pool(processes=args.workers) as pool:
        development_batches = list(pool.imap_unordered(run_batch, development_tasks, chunksize=1))
    development_rows = [row for batch in development_batches for row in batch]
    development_summary = {}
    selected_by_policy = {}
    for policy in POLICIES:
        development_summary[policy] = {}
        for layout_id in candidates:
            rows = [row for row in development_rows
                    if row["layout_id"] == layout_id and row["policy"] == policy]
            development_summary[policy][layout_id] = summarize(rows)
        selected_by_policy[policy] = max(
            candidates, key=lambda layout_id: selection_key(
                development_summary[policy][layout_id]))

    naive_path, naive_key = args.naive_layout.split(":", 1)
    current_path, current_key = args.current_layout.split(":", 1)
    naive_payload = json.loads(Path(naive_path).resolve().read_text(encoding="utf-8"))
    current_payload = json.loads(Path(current_path).resolve().read_text(encoding="utf-8"))
    role_layouts = {
        "naive_two_rows": legacy_layout_to_headless(naive_payload, naive_key),
        "current_trajectory_margin": legacy_layout_to_headless(current_payload, current_key),
        "general_observability": candidates[general_id],
        "bayesian_optimized": candidates[selected_by_policy["bayesian"]],
        "pomdp_optimized": candidates[selected_by_policy["pomdp"]],
    }
    role_layout_ids = {
        "naive_two_rows": "naive_two_rows",
        "current_trajectory_margin": "current_trajectory_margin",
        "general_observability": general_id,
        "bayesian_optimized": selected_by_policy["bayesian"],
        "pomdp_optimized": selected_by_policy["pomdp"],
    }
    evaluation_tasks = [
        (role_layout_ids[role], layout, role, policy,
         args.evaluation_repetitions, args.evaluation_seed, config)
        for role, layout in role_layouts.items() for policy in POLICIES
    ]
    with Pool(processes=args.workers) as pool:
        evaluation_batches = list(pool.imap_unordered(run_batch, evaluation_tasks, chunksize=1))
    evaluation_rows = [row for batch in evaluation_batches for row in batch]

    matrix = {
        role: {
            policy: summarize([
                row for row in evaluation_rows
                if row["layout_role"] == role and row["policy"] == policy])
            for policy in POLICIES
        } for role in role_layouts
    }
    rng = np.random.default_rng(args.evaluation_seed + 99173)
    paired_vs_naive = {
        role: {
            policy: {
                metric: paired_role_delta(
                    evaluation_rows, role, "naive_two_rows", policy,
                    metric, rng, args.bootstrap_samples)
                for metric in METRICS
            } for policy in POLICIES
        } for role in role_layouts if role != "naive_two_rows"
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "development_episodes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(development_rows[0]))
        writer.writeheader(); writer.writerows(development_rows)
    with open(output_dir / "evaluation_episodes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evaluation_rows[0]))
        writer.writeheader(); writer.writerows(evaluation_rows)

    report = {
        "schema_version": 1,
        "hypothesis": (
            "A layout chosen for algorithm-independent intent observability will "
            "improve both Bayesian and POMDP shared autonomy, whereas layouts "
            "selected for one algorithm may transfer less consistently."),
        "selection_evaluation_split": {
            "development_seed_base": args.development_seed,
            "evaluation_seed_base": args.evaluation_seed,
            "development_repetitions_per_target": args.development_repetitions,
            "evaluation_repetitions_per_target": args.evaluation_repetitions,
            "paired_evaluation_seeds": True,
        },
        "general_observability_formulation": {
            "primary_objective": "maximize mean per-target nearest-neighbor start-direction angle",
            "tie_breaker": "maximize minimum pairwise start-direction angle",
            "uses_sa_outcomes": False,
            "constraint_note": "candidate bank contains physically feasible tabletop layouts",
        },
        "algorithm_specific_selection_rule": [
            "maximize development intent correctness",
            "then minimize development first-correct-confidence time (failure capped)",
            "then minimize development wrong-confident fraction",
            "then maximize development grasp success",
        ],
        "candidate_bank": {
            "manifest": str(manifest_path),
            "count": len(candidates),
            "seed": manifest.get("seed"),
        },
        "noise_profile": args.noise_profile,
        "config": config_dict(config),
        "selected_layout_ids": {
            "general_observability": general_id,
            "bayesian_optimized": selected_by_policy["bayesian"],
            "pomdp_optimized": selected_by_policy["pomdp"],
        },
        "selected_geometry": {
            role: geometry_observability(layout) for role, layout in role_layouts.items()
        },
        "development_summary": development_summary,
        "evaluation_matrix": matrix,
        "paired_delta_vs_naive": paired_vs_naive,
        "delta_sign_note": "selected minus naive; lower is better for time/cost metrics",
    }
    (output_dir / "cross_optimization_transfer.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    roles = list(role_layouts)
    labels = [
        "Naive\ntwo rows", "Current\ntrajectory margin", "General\nobservability",
        "Bayesian-\noptimized", "POMDP-\noptimized",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), constrained_layout=True)
    plot_metrics = (
        ("grasp_success", "Grasp success", 100.0, True),
        ("failure_capped_completion_sec", "Failure-capped time (s)", 1.0, False),
        ("first_correct_confident_sec_capped", "First correct confidence (s; capped)", 1.0, False),
    )
    width = 0.36
    x = np.arange(len(roles))
    colors = {"bayesian": "#3977a8", "pomdp": "#d66a3a"}
    for axis, (metric, title, scale, higher) in zip(axes, plot_metrics):
        for policy_index, policy in enumerate(POLICIES):
            means = [matrix[role][policy][metric] * scale for role in roles]
            sds = [matrix[role][policy][metric + "_sd"] * scale for role in roles]
            axis.bar(x + (policy_index - 0.5) * width, means, width,
                     yerr=sds, capsize=2, color=colors[policy], alpha=0.88,
                     label=policy.upper())
        axis.set_title(title + (" (higher is better)" if higher else " (lower is better)"))
        axis.set_xticks(x); axis.set_xticklabels(labels, fontsize=8)
        axis.grid(axis="y", alpha=0.25)
        if metric == "grasp_success": axis.set_ylabel("Percent")
    axes[0].legend(frameon=False)
    fig.suptitle("Cross-optimization transfer on held-out paired episodes\nBars show mean ± 1 SD across episodes",
                 fontweight="bold")
    fig.savefig(output_dir / "cross_optimization_transfer.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({
        "output_dir": str(output_dir),
        "selected_layout_ids": report["selected_layout_ids"],
        "development_episodes": len(development_rows),
        "evaluation_episodes": len(evaluation_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
