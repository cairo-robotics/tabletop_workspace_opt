#!/usr/bin/env python3
"""Plot learned goal-Q training and paired analytical-baseline results."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LEARNED_COLOR = "#2F6FDB"
ANALYTICAL_COLOR = "#F28E2B"
GRID_COLOR = "#D9DEE7"


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _percent_labels(axis, bars, digits=1):
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 1.0,
            f"{value:.{digits}f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _value_labels(axis, bars, digits=3, suffix=""):
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:.{digits}f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-metrics",
        default=str(root / "results/learned_q/sandwich_goal_q_real_starts_metrics.json"),
    )
    parser.add_argument(
        "--closed-loop",
        default=str(
            root
            / "results/learned_q/sandwich_goal_q_real_starts_closed_loop.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(root / "results/learned_q/learned_q_vs_analytical.png"),
    )
    args = parser.parse_args()

    training = _load_json(args.training_metrics)
    evaluation = _load_json(args.closed_loop)
    learned = evaluation["summary"]["learned"]
    analytical = evaluation["summary"]["direct_goal"]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": "#343A40",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    fig.suptitle(
        "Learned Goal-Q: Training Convergence and Closed-Loop Evaluation",
        fontsize=17,
        fontweight="bold",
    )

    # A: validation convergence. The analytical controller has no training curve.
    axis = axes[0, 0]
    history = training["validation_history"]
    steps = np.asarray([row["step"] for row in history], dtype=float)
    losses = np.asarray([row["bellman_huber_loss"] for row in history], dtype=float)
    axis.plot(steps, losses, color=LEARNED_COLOR, linewidth=2.3, marker="o", markersize=4)
    best_step = float(training["best_step"])
    best_index = int(np.argmin(np.abs(steps - best_step)))
    axis.scatter(
        [steps[best_index]],
        [losses[best_index]],
        color="#1B9E77",
        edgecolor="white",
        linewidth=1.0,
        s=85,
        zorder=4,
        label=f"best checkpoint: {int(best_step):,}",
    )
    axis.axvline(best_step, color="#1B9E77", linestyle="--", linewidth=1.0, alpha=0.7)
    axis.set_title("A. Offline FQI convergence")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Validation Bellman Huber loss")
    axis.legend(frameon=False)
    axis.grid(axis="both", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    # B: paired episode outcomes.
    axis = axes[0, 1]
    outcome_names = ["Success", "Collision-free", "IK-valid", "Joint-safe"]
    learned_outcomes = np.asarray(
        [
            learned["success_rate"],
            1.0 - learned["collision_episode_rate"],
            1.0 - learned["ik_failure_episode_rate"],
            1.0 - learned["dangerous_joint_motion_episode_rate"],
        ]
    ) * 100.0
    analytical_outcomes = np.asarray(
        [
            analytical["success_rate"],
            1.0 - analytical["collision_episode_rate"],
            1.0 - analytical["ik_failure_episode_rate"],
            1.0 - analytical["dangerous_joint_motion_episode_rate"],
        ]
    ) * 100.0
    x = np.arange(len(outcome_names))
    width = 0.36
    bars_a = axis.bar(
        x - width / 2, learned_outcomes, width, color=LEARNED_COLOR, label="Learned Q"
    )
    bars_b = axis.bar(
        x + width / 2,
        analytical_outcomes,
        width,
        color=ANALYTICAL_COLOR,
        label="Analytical",
    )
    _percent_labels(axis, bars_a)
    _percent_labels(axis, bars_b)
    axis.set_ylim(90, 103.5)
    axis.set_xticks(x, outcome_names)
    axis.set_ylabel("Episode rate (%)")
    axis.set_title("B. Closed-loop outcome (higher is better)")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    # C: normalized efficiency exposes small differences on a common scale.
    axis = axes[0, 2]
    efficiency_names = ["Steps", "Path length", "Accumulated cost"]
    learned_efficiency = np.asarray(
        [
            learned["mean_steps_success"],
            learned["mean_path_length_m"],
            learned["mean_accumulated_cost"],
        ]
    )
    analytical_efficiency = np.asarray(
        [
            analytical["mean_steps_success"],
            analytical["mean_path_length_m"],
            analytical["mean_accumulated_cost"],
        ]
    )
    normalized = learned_efficiency / analytical_efficiency
    bars = axis.bar(efficiency_names, normalized, color=LEARNED_COLOR, width=0.58)
    axis.axhline(1.0, color=ANALYTICAL_COLOR, linewidth=2.0, label="Analytical = 1.0")
    _value_labels(axis, bars, digits=3, suffix="x")
    axis.set_ylim(0.94, max(1.10, float(normalized.max()) + 0.04))
    axis.set_ylabel("Learned / analytical ratio")
    axis.set_title("C. Execution efficiency (lower is better)")
    axis.legend(frameon=False)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    # D: start-profile generalization.
    axis = axes[1, 0]
    learned_starts = evaluation["per_start_profile"]["learned"]
    analytical_starts = evaluation["per_start_profile"]["direct_goal"]
    start_names = [name for name in ("plate", "home", "object_hover", "random_valid") if name in learned_starts]
    learned_rates = np.asarray([learned_starts[name]["success_rate"] for name in start_names]) * 100.0
    analytical_rates = np.asarray([analytical_starts[name]["success_rate"] for name in start_names]) * 100.0
    x = np.arange(len(start_names))
    bars_a = axis.bar(x - width / 2, learned_rates, width, color=LEARNED_COLOR)
    bars_b = axis.bar(x + width / 2, analytical_rates, width, color=ANALYTICAL_COLOR)
    _percent_labels(axis, bars_a)
    _percent_labels(axis, bars_b)
    axis.set_ylim(90, 103.5)
    axis.set_xticks(x, [name.replace("_", "\n") for name in start_names])
    axis.set_ylabel("Success rate (%)")
    axis.set_title("D. Generalization by start profile")
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    # E: per-goal success highlights whether failures are systematic.
    axis = axes[1, 1]
    learned_goals = evaluation["per_goal"]["learned"]
    analytical_goals = evaluation["per_goal"]["direct_goal"]
    goal_names = list(learned_goals.keys())
    learned_goal_rates = np.asarray([learned_goals[name]["success_rate"] for name in goal_names]) * 100.0
    analytical_goal_rates = np.asarray([analytical_goals[name]["success_rate"] for name in goal_names]) * 100.0
    x = np.arange(len(goal_names))
    bars_a = axis.bar(x - width / 2, learned_goal_rates, width, color=LEARNED_COLOR)
    bars_b = axis.bar(x + width / 2, analytical_goal_rates, width, color=ANALYTICAL_COLOR)
    axis.set_ylim(90, 102.0)
    axis.set_xticks(x, [name.replace("_", "\n") for name in goal_names], rotation=0)
    axis.set_ylabel("Success rate (%)")
    axis.set_title("E. Generalization by target")
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    # F: latency uses a log axis because the analytical calculation is tiny.
    axis = axes[1, 2]
    latency_names = ["Mean", "P95"]
    learned_latency = [
        learned["mean_inference_latency_ms"],
        learned["p95_inference_latency_ms"],
    ]
    analytical_latency = [
        analytical["mean_inference_latency_ms"],
        analytical["p95_inference_latency_ms"],
    ]
    x = np.arange(len(latency_names))
    bars_a = axis.bar(x - width / 2, learned_latency, width, color=LEARNED_COLOR, label="Learned Q")
    bars_b = axis.bar(x + width / 2, analytical_latency, width, color=ANALYTICAL_COLOR, label="Analytical")
    _value_labels(axis, bars_a, digits=3, suffix=" ms")
    _value_labels(axis, bars_b, digits=3, suffix=" ms")
    axis.set_yscale("log")
    axis.set_xticks(x, latency_names)
    axis.set_ylabel("Inference latency (ms, log scale)")
    axis.set_title("F. Policy computation latency")
    axis.legend(frameon=False)
    axis.grid(axis="y", which="both", color=GRID_COLOR, linewidth=0.7, alpha=0.75)

    episode_count = int(learned["episodes"])
    fig.text(
        0.5,
        0.005,
        f"Paired MuJoCo evaluation: {episode_count} episodes per policy. "
        "Analytical denotes the direct-goal cost-to-go baseline; it has no training phase.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4F5661",
    )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"output": str(output), "episodes_per_policy": episode_count}, indent=2))


if __name__ == "__main__":
    main()
