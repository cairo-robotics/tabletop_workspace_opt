#!/usr/bin/env python3
"""Create the compact, single-column failure-decomposition paper figure.

The source analysis labels the lower controller ``pomdp_learned_q``.  The
paper-facing panel title is ``QMDP`` because learned goal-conditioned action
values are used by that QMDP controller; retaining the source key here makes
the data provenance explicit.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PANELS = (("bayesian", "(a) Boltzmann/MAP"),
          ("pomdp_learned_q", "(b) POMDP/QMDP"))
CONDITIONS = (("random", "Random"), ("optimized", "Optimized"))
CATEGORIES = (
    ("wrong_commit", "Wrong commit", "#D55E00", "///"),
    ("timeout", "Timeout", "#7B61A8", "\\\\\\"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="mechanism_analysis.json")
    parser.add_argument("--output-stem", required=True,
                        help="Output path without extension")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_stem = Path(args.output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as handle:
        breakdown = json.load(handle)["failure_breakdown"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # 3.5 in is IEEE single-column width.
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.05), sharey=True)
    x = np.arange(len(CONDITIONS))

    for ax, (algorithm, title) in zip(axes, PANELS):
        bottoms = np.zeros(len(CONDITIONS))
        # Stack only the two substantively meaningful failure modes.  The
        # total labels below still include all failures; omitted "other"
        # failures are below 1% in every condition.
        totals = np.asarray([
            100.0 * (1.0 - breakdown[algorithm][condition]["rates"]["success"])
            for condition, _ in CONDITIONS
        ])
        for category, label, color, hatch in CATEGORIES:
            values = np.asarray([
                100.0 * breakdown[algorithm][condition]["rates"][category]
                for condition, _ in CONDITIONS
            ])
            ax.bar(x, values, width=0.58, bottom=bottoms, label=label,
                   color=color, edgecolor="white", linewidth=0.55,
                   hatch=hatch)
            for bar_x, value, bottom in zip(x, values, bottoms):
                if value >= 3.0:
                    ax.text(bar_x, bottom + value / 2.0, f"{value:.1f}",
                            ha="center", va="center", color="white",
                            fontsize=6.3, fontweight="bold")
            bottoms += values

        for bar_x, total in zip(x, totals):
            ax.text(bar_x, total + 1.0, f"{total:.1f}%", ha="center",
                    va="bottom", fontsize=6.5)

        ax.set_title(title, loc="left", fontweight="bold", pad=4)
        ax.set_xticks(x, [label for _, label in CONDITIONS])
        ax.set_ylabel("Failure rate (%)")
        ax.set_ylim(0, 42)
        ax.set_yticks(np.arange(0, 41, 10))
        ax.grid(axis="y", color="#D0D0D0", linewidth=0.55, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
               handlelength=1.5, handletextpad=0.35)
    fig.subplots_adjust(top=0.91, bottom=0.09, left=0.18, right=0.98, hspace=0.35)

    metadata = {
        "Title": "Failure decomposition across workspace layouts",
        "Subject": f"Generated from {input_path}",
    }
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight",
                metadata=metadata)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600,
                bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight",
                metadata={"Title": metadata["Title"],
                          "Description": metadata["Subject"]})

    print(output_stem.with_suffix(".pdf"))
    print(output_stem.with_suffix(".png"))
    print(output_stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
