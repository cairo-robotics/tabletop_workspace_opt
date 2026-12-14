#!/usr/bin/env python3
"""Minimal descriptor dumbbell annotation for the breakfast teaser."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/breakfast_descriptor_transfer_v1/layout_results.csv"
OUTPUT = ROOT / "results/paper_figures/breakfast_descriptor_dumbbell"
BASELINE_ID = "breakfast_random_031"
SELECTED_ID = "breakfast_random_006"


def main():
    frame = pd.read_csv(INPUT).set_index("layout_id")
    baseline = frame.loc[BASELINE_ID]
    selected = frame.loc[SELECTED_ID]

    rows = [
        ("Static angle", baseline.J_obs, selected.J_obs, 65.0, "{:.1f}°"),
        ("Task separability", baseline.J_task, selected.J_task, .285, "{:.3f}"),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(4.25, 1.55))
    ax.set_xlim(-.46, 1.08)
    ax.set_ylim(-.48, 1.35)
    ax.axis("off")

    gray = "#8F969D"
    green = "#159D77"
    line = "#B8BDC2"
    left, span = 0.02, .94

    # Legend-like column identities, without adding a conventional chart legend.
    ax.scatter(.45, 1.22, s=34, color=gray, zorder=4)
    ax.text(.49, 1.22, "Unoptimized", va="center", ha="left", fontsize=8.0)
    ax.scatter(.78, 1.22, s=34, color=green, zorder=4)
    ax.text(.82, 1.22, r"$J_{\mathrm{task}}$-selected", va="center", ha="left", fontsize=8.0)

    for y, (label, base_value, selected_value, scale_max, fmt) in zip((.72, .05), rows):
        base_x = left + span * base_value / scale_max
        selected_x = left + span * selected_value / scale_max
        ax.text(-.43, y, label, va="center", ha="left", fontsize=8.6, weight="bold")
        ax.plot([base_x, selected_x], [y, y], color=line, linewidth=1.8,
                solid_capstyle="round", zorder=1)
        ax.scatter(base_x, y, s=54, color=gray, edgecolor="white", linewidth=.6, zorder=3)
        ax.scatter(selected_x, y, s=54, color=green, edgecolor="white", linewidth=.6, zorder=3)
        close = abs(selected_x - base_x) < .12
        base_label_x = base_x - (.018 if close else 0)
        selected_label_x = selected_x + (.018 if close else 0)
        ax.text(base_label_x, y - .18, fmt.format(base_value), va="top",
                ha="right" if close else "center",
                fontsize=7.6, color="#555A5F")
        ax.text(selected_label_x, y - .18, fmt.format(selected_value), va="top",
                ha="left" if close else "center",
                fontsize=7.6, color="#08785B", weight="bold")

    fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.98)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT.with_suffix(f".{suffix}"),
                    dpi=500 if suffix == "png" else None,
                    transparent=True, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
