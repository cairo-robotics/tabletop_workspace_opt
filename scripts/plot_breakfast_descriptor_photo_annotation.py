#!/usr/bin/env python3
"""Compact descriptor comparison for the real-workspace teaser photos."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/breakfast_descriptor_transfer_v1/layout_results.csv"
OUTPUT = ROOT / "results/paper_figures/breakfast_descriptor_photo_annotation"
OUTPUT_STATIC = ROOT / "results/paper_figures/breakfast_descriptor_static_small"
OUTPUT_TASK = ROOT / "results/paper_figures/breakfast_descriptor_task_small"
BASELINE_ID = "breakfast_random_031"
SELECTED_ID = "breakfast_random_006"


def main():
    frame = pd.read_csv(INPUT).set_index("layout_id")
    baseline = frame.loc[BASELINE_ID]
    selected = frame.loc[SELECTED_ID]

    labels = ["Unoptimized", r"$J_{\mathrm{task}}$-selected"]
    colors = ["#9EA5AC", "#159D77"]
    obs = np.asarray([baseline.J_obs, selected.J_obs])
    task = np.asarray([baseline.J_task, selected.J_task])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.4,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(5.25, 2.05))
    x = np.arange(2)
    for ax, values, title, ylabel, ylim, fmt in (
        (axes[0], obs, r"Static observability $\bar{J}_{\mathrm{obs}}$",
         "Mean nearest-goal angle (deg)", (0, 68), "{:.1f}°"),
        (axes[1], task, r"Task-conditioned separability $J_{\mathrm{task}}$",
         "Trajectory separability", (0, .31), "{:.3f}"),
    ):
        bars = ax.bar(x, values, width=.58, color=colors, edgecolor="none", zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .035 * ylim[1],
                    fmt.format(value), ha="center", va="bottom", fontsize=7.8,
                    weight="bold", color="#333333")
        ax.set_title(title, weight="bold", pad=5)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#D8DDE1", linewidth=.55, alpha=.9, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=0, pad=4)

    fig.subplots_adjust(left=.11, right=.995, bottom=.20, top=.83, wspace=.42)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT.with_suffix(f".{suffix}"),
                    dpi=500 if suffix == "png" else None,
                    transparent=True, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)

    # Small standalone panels for flexible single-column composition.
    standalone = (
        (obs, r"Static observability $\bar{J}_{\mathrm{obs}}$", (0, 74), "{:.1f}°", OUTPUT_STATIC),
        (task, r"Task-conditioned $J_{\mathrm{task}}$", (0, .36), "{:.3f}", OUTPUT_TASK),
    )
    for values, title, ylim, fmt, output in standalone:
        small_fig, small_ax = plt.subplots(figsize=(2.35, 1.45))
        bars = small_ax.bar(x, values, width=.56, color=colors, edgecolor="none", zorder=3)
        for bar, value in zip(bars, values):
            small_ax.text(bar.get_x() + bar.get_width() / 2,
                          value + .035 * ylim[1], fmt.format(value),
                          ha="center", va="bottom", fontsize=7.2,
                          weight="bold", color="#333333")
        small_ax.set_title(title, fontsize=8.3, weight="bold", pad=3)
        small_ax.set_xticks(x, ["Unoptimized", "Selected"])
        small_ax.set_ylim(*ylim)
        small_ax.grid(axis="y", color="#D8DDE1", linewidth=.45, alpha=.85, zorder=0)
        small_ax.spines[["top", "right", "left"]].set_visible(False)
        small_ax.tick_params(axis="y", length=0, labelsize=6.4)
        small_ax.tick_params(axis="x", length=0, labelsize=6.6, pad=2)
        small_fig.subplots_adjust(left=.14, right=.99, bottom=.22, top=.80)
        for suffix in ("png", "pdf", "svg"):
            small_fig.savefig(output.with_suffix(f".{suffix}"),
                              dpi=500 if suffix == "png" else None,
                              transparent=True, bbox_inches="tight", pad_inches=.018)
        plt.close(small_fig)


if __name__ == "__main__":
    main()
