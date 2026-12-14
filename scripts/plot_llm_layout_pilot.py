#!/usr/bin/env python3
"""Summarize and plot the small LLM layout pilot."""

import argparse
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ("optimized", "best_random", "median_random", "worst_random")
LABELS = ("Optimized", "Best random", "Median random", "Worst random")
COLORS = ("#1976D2", "#8290A5", "#9AA5B7", "#B0B8C5")


def wilson(successes, count, z=1.96):
    p = successes / count
    denom = 1.0 + z * z / count
    center = (p + z * z / (2.0 * count)) / denom
    half = z * math.sqrt(p * (1.0 - p) / count + z * z / (4.0 * count * count)) / denom
    return center - half, center + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_layout_pilot_v1", "summary.json"))
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_layout_pilot_v1", "llm_layout_pilot_summary.png"))
    parser.add_argument("--analysis-output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_layout_pilot_v1", "analysis.json"))
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = [row for row in payload["episodes"] if row["status"] == "ok"]

    analysis = {"layout": {}, "by_target": {}}
    for label in ORDER:
        selected = [row for row in rows if row["layout_label"] == label]
        successes = sum(bool(row["result"]["grasp_success"]) for row in selected)
        low, high = wilson(successes, len(selected))
        analysis["layout"][label] = {
            "episodes": len(selected), "successes": successes,
            "success_rate": successes / len(selected), "wilson_ci95_low": low,
            "wilson_ci95_high": high,
            "correct_commit_rate": float(np.mean([row["result"]["intent_correct"] for row in selected])),
            "mean_completion_time_sec": float(np.mean([row["result"]["completion_time_sec"] for row in selected])),
            "mean_llm_decisions": float(np.mean([row["llm_decision_count"] for row in selected])),
        }
    target_ids = sorted({row["target_id"] for row in rows})
    for target_id in target_ids:
        analysis["by_target"][target_id] = {}
        for label in ORDER:
            selected = [row for row in rows if row["layout_label"] == label and row["target_id"] == target_id]
            analysis["by_target"][target_id][label] = {
                "successes": sum(bool(row["result"]["grasp_success"]) for row in selected),
                "episodes": len(selected),
            }
    with open(args.analysis_output, "w", encoding="utf-8") as handle:
        json.dump(analysis, handle, indent=2, sort_keys=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    x = np.arange(len(ORDER))
    rates = np.asarray([analysis["layout"][label]["success_rate"] for label in ORDER]) * 100.0
    lows = np.asarray([analysis["layout"][label]["wilson_ci95_low"] for label in ORDER]) * 100.0
    highs = np.asarray([analysis["layout"][label]["wilson_ci95_high"] for label in ORDER]) * 100.0
    axes[0].bar(x, rates, color=COLORS, width=0.7)
    axes[0].errorbar(x, rates, yerr=np.asarray([rates - lows, highs - rates]), fmt="none",
                     color="#263238", capsize=5, linewidth=1.6)
    axes[0].set_xticks(x, LABELS, rotation=12)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Grasp success (%) · Wilson 95% CI")
    axes[0].set_title("Closed-loop task success", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    for index, value in enumerate(rates):
        axes[0].text(index, value + 2.0, "{:.1f}%".format(value), ha="center", fontsize=9)

    width = 0.18
    target_x = np.arange(len(target_ids))
    for index, label in enumerate(ORDER):
        values = [100.0 * analysis["by_target"][target][label]["successes"] /
                  analysis["by_target"][target][label]["episodes"] for target in target_ids]
        axes[1].bar(target_x + (index - 1.5) * width, values, width,
                    color=COLORS[index], label=LABELS[index])
    axes[1].set_xticks(target_x, target_ids)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Target ID")
    axes[1].set_ylabel("Grasp success (%)")
    axes[1].set_title("Target-level outcomes", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("OpenAI LLM virtual user · Bayesian SA · realistic motor noise\n"
                 "4 layouts × 7 targets × 3 repetitions = 84 episodes",
                 fontsize=13, fontweight="bold")
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    print(os.path.abspath(args.output))
    print(os.path.abspath(args.analysis_output))


if __name__ == "__main__":
    main()
