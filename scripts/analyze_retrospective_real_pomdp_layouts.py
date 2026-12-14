#!/usr/bin/env python3
"""Retrospective paired analysis of the 2026-09-16 real-robot POMDP runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUTPUT = ROOT / "results/retrospective_real_pomdp_layout_v1"

BASELINE = [
    "user_study_trials_20260916_141334.jsonl",
    "user_study_trials_20260916_151511.jsonl",
    "user_study_trials_20260916_151815.jsonl",
]
OPTIMIZED = [
    "user_study_trials_20260916_142419.jsonl",
    "user_study_trials_20260916_150551.jsonl",
    "user_study_trials_20260916_150928.jsonl",
]
METRICS = [
    "time_to_first_correct_lock_sec",
    "time_to_commit_sec",
    "teleop_time_sec",
    "active_joystick_time_sec",
    "teleop_distance_m",
]


def read_block(filename, layout, repetition):
    rows = []
    with (LOGS / filename).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            # Plate placement has only one candidate and cannot test intent separation.
            if row.get("committed_goal_label") == "plate_destination":
                continue
            row["layout_condition"] = layout
            row["repetition"] = repetition
            row["source_file"] = filename
            row["target"] = row.get("committed_goal_label", "")
            rows.append(row)
    return rows


def paired_bootstrap(values, samples=10000, seed=20261120):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def block_bootstrap(differences, samples=10000, seed=20261121):
    """Resample the three run blocks, retaining all four targets per block."""
    by_block = differences.groupby(level="repetition").mean().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(by_block, size=(samples, len(by_block)), replace=True).mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def main():
    rows = []
    for repetition, filename in enumerate(BASELINE):
        rows.extend(read_block(filename, "Unoptimized", repetition))
    for repetition, filename in enumerate(OPTIMIZED):
        rows.extend(read_block(filename, "Optimized", repetition))
    frame = pd.DataFrame(rows)

    expected_targets = {
        "bread_bottom_grasp", "cheese_grasp", "beef_patty_grasp", "bread_top_grasp"
    }
    assert len(frame) == 24
    assert set(frame.target) == expected_targets
    coverage = frame.groupby(["layout_condition", "repetition"]).target.nunique()
    assert (coverage == 4).all()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    keep = [
        "layout_condition", "repetition", "target", "trial_id", "source_file",
        "correct_inference", "success", *METRICS,
    ]
    frame[keep].to_csv(OUTPUT / "selection_trials.csv", index=False)

    summary_rows = []
    for condition, group in frame.groupby("layout_condition"):
        summary_rows.append({
            "layout_condition": condition,
            "episodes": len(group),
            "targets": group.target.nunique(),
            "correct_inference_rate": group.correct_inference.astype(float).mean(),
            "success_rate": group.success.astype(float).mean(),
            **{f"{metric}_mean": pd.to_numeric(group[metric]).mean() for metric in METRICS},
            **{f"{metric}_median": pd.to_numeric(group[metric]).median() for metric in METRICS},
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "condition_summary.csv", index=False)

    paired = frame.pivot(index=["repetition", "target"], columns="layout_condition", values=METRICS)
    paired_rows = []
    for metric in METRICS:
        differences = paired[(metric, "Optimized")] - paired[(metric, "Unoptimized")]
        mean, low, high = paired_bootstrap(differences.to_numpy())
        block_low, block_high = block_bootstrap(differences)
        paired_rows.append({
            "metric": metric,
            "pairs": len(differences),
            "optimized_minus_unoptimized_mean": mean,
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
            "block_bootstrap_ci95_low": block_low,
            "block_bootstrap_ci95_high": block_high,
            "pairs_favoring_optimized": int((differences < 0).sum()),
        })
    paired_results = pd.DataFrame(paired_rows)
    paired_results.to_csv(OUTPUT / "paired_differences.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45))
    plot_metrics = [
        ("time_to_first_correct_lock_sec", "(a) First correct lock", "Time (s)"),
        ("time_to_commit_sec", "(b) Commitment", "Time (s)"),
    ]
    for ax, (metric, title, ylabel) in zip(axes, plot_metrics):
        for _, row in paired.iterrows():
            ax.plot([0, 1], [row[(metric, "Unoptimized")], row[(metric, "Optimized")]],
                    color="#B7BCC1", linewidth=.75, alpha=.7, zorder=1)
        means = [frame.loc[frame.layout_condition == c, metric].mean()
                 for c in ("Unoptimized", "Optimized")]
        ax.scatter([0, 1], means, s=48, color=["#8F969D", "#159D77"],
                   edgecolor="white", linewidth=.7, zorder=4)
        ax.set_xticks([0, 1], ["Unoptimized", "Optimized"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, weight="bold", pad=4)
        ax.grid(axis="y", color="#D9DDE1", linewidth=.5, alpha=.85)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.09, right=.99, bottom=.19, top=.87, wspace=.32)
    fig.savefig(OUTPUT / "paired_timing.png", dpi=400, bbox_inches="tight", pad_inches=.025)
    fig.savefig(OUTPUT / "paired_timing.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)

    s = summary.set_index("layout_condition")
    report = f"""# Retrospective real-robot POMDP layout analysis

## Dataset

- Date: 2026-09-16.
- Three complete unoptimized blocks and three complete optimized blocks.
- Four sandwich selection targets per block; plate-placement steps excluded.
- 12 matched selection episodes per layout (24 total).
- Same target set and target order in every block.
- One interrupted standalone optimized trial (`20260916_150338`) excluded a priori because it was not a complete matched block.

## Descriptive results

| Metric | Unoptimized | Optimized |
|---|---:|---:|
| Correct inference | {s.loc['Unoptimized','correct_inference_rate']:.1%} | {s.loc['Optimized','correct_inference_rate']:.1%} |
| Task success | {s.loc['Unoptimized','success_rate']:.1%} | {s.loc['Optimized','success_rate']:.1%} |
| First correct lock, mean | {s.loc['Unoptimized','time_to_first_correct_lock_sec_mean']:.2f} s | {s.loc['Optimized','time_to_first_correct_lock_sec_mean']:.2f} s |
| Commitment time, mean | {s.loc['Unoptimized','time_to_commit_sec_mean']:.2f} s | {s.loc['Optimized','time_to_commit_sec_mean']:.2f} s |
| Teleoperation time, mean | {s.loc['Unoptimized','teleop_time_sec_mean']:.2f} s | {s.loc['Optimized','teleop_time_sec_mean']:.2f} s |
| Active joystick time, mean | {s.loc['Unoptimized','active_joystick_time_sec_mean']:.2f} s | {s.loc['Optimized','active_joystick_time_sec_mean']:.2f} s |
| Teleoperation distance, mean | {s.loc['Unoptimized','teleop_distance_m_mean']:.3f} m | {s.loc['Optimized','teleop_distance_m_mean']:.3f} m |

## Interpretation limits

This is a retrospective engineering validation, not a controlled user study. The logs do not contain raw joystick axes or explicit layout coordinates, the operator identity is not recorded, and controller configuration equivalence must be established from launch/configuration provenance before publication. The dataset covers four of the seven sandwich targets and does not test the breakfast task or the new task-conditioned layout directly.
"""
    (OUTPUT / "SUMMARY.md").write_text(report)
    print(report)
    print("\nPaired differences (optimized - unoptimized):")
    print(paired_results.to_string(index=False))


if __name__ == "__main__":
    main()
