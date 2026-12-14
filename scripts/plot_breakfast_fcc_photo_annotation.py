#!/usr/bin/env python3
"""Create a compact FCC chart for overlaying on the real-workspace photo."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/breakfast_descriptor_transfer_v1/layout_results.csv"
OUTPUT = ROOT / "results/paper_figures/breakfast_fcc_photo_annotation"
OPTIMIZED_ID = "breakfast_random_006"


def main():
    frame = pd.read_csv(INPUT)
    bank = frame[frame.layout_id.str.startswith("breakfast_random")]
    optimized = bank.loc[bank.layout_id == OPTIMIZED_ID].iloc[0]

    labels = ["Boltzmann/MAP", "POMDP/QMDP"]
    population = np.asarray([bank.bayesian_fcc.mean(), bank.pomdp_fcc.mean()])
    selected = np.asarray([optimized.bayesian_fcc, optimized.pomdp_fcc])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.5,
        }
    )

    fig, ax = plt.subplots(figsize=(4.25, 2.20))
    y = np.arange(len(labels))
    height = .26
    gray = "#A7ADB4"
    green = "#159D77"

    ax.barh(y + height / 1.7, population, height=height, color=gray,
            label="Mean over 100 layouts", zorder=2)
    ax.barh(y - height / 1.7, selected, height=height, color=green,
            label=r"$J_{\mathrm{task}}$-selected layout", zorder=3)

    for index in range(len(labels)):
        ax.text(population[index] + .07, y[index] + height / 1.7,
                f"{population[index]:.2f} s", va="center", ha="left",
                fontsize=7.5, color="#555B61")
        ax.text(selected[index] + .07, y[index] - height / 1.7,
                f"{selected[index]:.2f} s", va="center", ha="left",
                fontsize=7.5, color="#08785B", weight="bold")

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.8)
    ax.set_xlabel("Time (s)")
    fig.text(.59, .965, "Failure-capped time to correct confidence", ha="center",
             va="top", fontsize=10.0, weight="bold")
    ax.grid(axis="x", color="#D9DDE1", linewidth=.55, alpha=.9, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.10),
              ncol=2, handlelength=1.3, columnspacing=1.0)

    fig.subplots_adjust(left=.245, right=.985, bottom=.22, top=.66)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=500, transparent=True,
                bbox_inches="tight", pad_inches=.025)
    fig.savefig(OUTPUT.with_suffix(".pdf"), transparent=True,
                bbox_inches="tight", pad_inches=.025)
    fig.savefig(OUTPUT.with_suffix(".svg"), transparent=True,
                bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


if __name__ == "__main__":
    main()
