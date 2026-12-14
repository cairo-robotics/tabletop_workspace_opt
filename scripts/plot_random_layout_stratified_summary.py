#!/usr/bin/env python3
"""Plot formal optimized-vs-stratified-random layout results."""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = ("bayesian", "pomdp")
POLICY_LABELS = {"bayesian": "Bayesian SA", "pomdp": "POMDP SA"}
DIFFICULTY_LABELS = ("Worst", "Q1", "Median", "Q3", "Best")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "random_layout_stratified_7cm_v1",
        "random_layout_summary.json"))
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "random_layout_stratified_7cm_v1",
        "random_layout_stratified_summary.png"))
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        payload = json.load(handle)

    layout_ids = payload["layout_ids"]
    if len(layout_ids) != len(DIFFICULTY_LABELS):
        raise ValueError("Expected five ordered stratified layouts")
    rows = {(row["layout_id"], row["policy"]): row for row in payload["results"]}
    x = np.arange(len(layout_ids), dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    width = 0.18
    offsets = {
        ("baseline", "bayesian"): -1.5 * width,
        ("baseline", "pomdp"): -0.5 * width,
        ("optimized", "bayesian"): 0.5 * width,
        ("optimized", "pomdp"): 1.5 * width,
    }
    colors = {"baseline": "#8A94A6", "optimized": "#1976D2"}
    hatches = {"bayesian": "", "pomdp": "//"}
    for layout in ("baseline", "optimized"):
        field = "baseline_success" if layout == "baseline" else "optimized_success"
        for policy in POLICIES:
            values = [100.0 * rows[(layout_id, policy)][field] for layout_id in layout_ids]
            axes[0].bar(
                x + offsets[(layout, policy)], values, width,
                color=colors[layout], edgecolor="white", linewidth=0.8,
                hatch=hatches[policy],
                label="{} · {}".format(
                    "Random" if layout == "baseline" else "Optimized",
                    POLICY_LABELS[policy]),
            )
    axes[0].set_title("Success across random-layout difficulty", fontweight="bold")
    axes[0].set_ylabel("Successful trials (%)")
    axes[0].set_xticks(x, DIFFICULTY_LABELS)
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower right")

    marker = {"bayesian": "o", "pomdp": "s"}
    policy_offset = {"bayesian": -0.06, "pomdp": 0.06}
    for policy in POLICIES:
        effects, lower, upper = [], [], []
        for layout_id in layout_ids:
            row = rows[(layout_id, policy)]
            effects.append(100.0 * row["success_improvement"])
            lower.append(100.0 * (row["success_improvement"] - row["success_ci95_low"]))
            upper.append(100.0 * (row["success_ci95_high"] - row["success_improvement"]))
        axes[1].errorbar(
            x + policy_offset[policy], effects, yerr=np.asarray([lower, upper]),
            fmt=marker[policy], markersize=7, capsize=4, linewidth=1.8,
            color="#263238" if policy == "bayesian" else "#D95F02",
            label=POLICY_LABELS[policy],
        )
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axes[1].set_title("Paired benefit of optimized layout", fontweight="bold")
    axes[1].set_ylabel("Success-rate improvement (percentage points)\n95% bootstrap CI")
    axes[1].set_xticks(x, DIFFICULTY_LABELS)
    axes[1].set_ylim(0, 60)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")

    trials = payload["episodes_per_goal"] * 7
    fig.suptitle(
        "7 cm sandwich set · Optimized vs. stratified random layouts\n"
        "{:,.0f} paired trials per random layout and controller · realistic user noise".format(trials),
        fontsize=13, fontweight="bold",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    print(os.path.abspath(args.output))


if __name__ == "__main__":
    main()
