#!/usr/bin/env python3
"""Plot the optimized-vs-unoptimized layout robustness experiment."""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILES = ("low", "realistic", "high")
PROFILE_LABELS = ("Low", "Realistic", "High")
POLICIES = ("bayesian", "pomdp")
POLICY_LABELS = {"bayesian": "Bayesian SA", "pomdp": "POMDP SA"}
COLORS = {"baseline": "#8A94A6", "optimized": "#1976D2"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "layout_robustness_7cm_v1",
        "robustness_summary.json"))
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "layout_robustness_7cm_v1",
        "layout_robustness_summary.png"))
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        payload = json.load(handle)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    x = np.arange(len(PROFILES), dtype=float)
    width = 0.18
    offsets = {
        ("baseline", "bayesian"): -1.5 * width,
        ("baseline", "pomdp"): -0.5 * width,
        ("optimized", "bayesian"): 0.5 * width,
        ("optimized", "pomdp"): 1.5 * width,
    }
    hatches = {"bayesian": "", "pomdp": "//"}
    for layout in ("baseline", "optimized"):
        for policy in POLICIES:
            values = [
                100.0 * payload["profiles"][profile]["summary"][layout][policy][
                    "mean_grasp_success"]
                for profile in PROFILES
            ]
            axes[0].bar(
                x + offsets[(layout, policy)], values, width,
                color=COLORS[layout], edgecolor="white", linewidth=0.8,
                hatch=hatches[policy],
                label="{} · {}".format(
                    "Unoptimized" if layout == "baseline" else "Optimized",
                    POLICY_LABELS[policy]),
            )
    axes[0].set_title("Task success across user-noise levels", fontweight="bold")
    axes[0].set_ylabel("Successful trials (%)")
    axes[0].set_xticks(x, PROFILE_LABELS)
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")

    marker = {"bayesian": "o", "pomdp": "s"}
    policy_offset = {"bayesian": -0.06, "pomdp": 0.06}
    for policy in POLICIES:
        effects, lower, upper = [], [], []
        for profile in PROFILES:
            stats = payload["profiles"][profile]["paired_bootstrap"][policy]["grasp_success"]
            effects.append(100.0 * stats["mean"])
            lower.append(100.0 * (stats["mean"] - stats["ci95_low"]))
            upper.append(100.0 * (stats["ci95_high"] - stats["mean"]))
        axes[1].errorbar(
            x + policy_offset[policy], effects, yerr=np.asarray([lower, upper]),
            fmt=marker[policy], markersize=7, capsize=4, linewidth=1.8,
            color="#263238" if policy == "bayesian" else "#D95F02",
            label=POLICY_LABELS[policy],
        )
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axes[1].set_title("Paired benefit of optimized layout", fontweight="bold")
    axes[1].set_ylabel("Success-rate improvement (percentage points)\n95% bootstrap CI")
    axes[1].set_xticks(x, PROFILE_LABELS)
    axes[1].set_ylim(0, 50)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")

    fig.suptitle(
        "7 cm sandwich set · Optimized vs. unoptimized workspace layout\n"
        "3,500 paired trials per noise level and controller",
        fontsize=13, fontweight="bold",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    print(os.path.abspath(args.output))


if __name__ == "__main__":
    main()
