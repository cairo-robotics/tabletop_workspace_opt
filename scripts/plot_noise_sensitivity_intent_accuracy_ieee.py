#!/usr/bin/env python3
"""Plot intent-accuracy layout effects and layout-bootstrap uncertainty.

Point estimates and 95% confidence intervals come from
``results/learned_q/noise_sensitivity_reachable_v1/``.  The intervals resample
the 10 held-out layout clusters, retaining targets and repetitions within each
sampled layout.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NOISE_LABELS = ("Low", "Medium", "High")
SERIES = (
    ("Boltzmann/MAP",
     (28.10, 17.14, 5.71),
     ((20.95, 35.24), (12.38, 21.43), (-2.38, 13.81)),
     "#D55E00", "o", "-"),
    ("POMDP/QMDP",
     (15.71, 8.57, -2.86),
     ((10.00, 22.38), (2.86, 14.29), (-9.05, 3.81)),
     "#0072B2", "s", "--"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-stem", required=True,
                        help="Output path without extension")
    args = parser.parse_args()

    output_stem = Path(args.output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    x = np.arange(len(NOISE_LABELS))
    fig, ax = plt.subplots(figsize=(3.5, 2.45))

    for label, values, intervals, color, marker, linestyle in SERIES:
        values = np.asarray(values, dtype=float)
        intervals = np.asarray(intervals, dtype=float)
        yerr = np.vstack((values - intervals[:, 0],
                          intervals[:, 1] - values))
        ax.errorbar(x, values, yerr=yerr, label=label, color=color,
                    marker=marker, linestyle=linestyle, linewidth=1.5,
                    markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.5, elinewidth=1.0, capsize=2.8,
                    capthick=1.0, zorder=3)

    ax.axhline(0, color="#555555", linewidth=0.85, linestyle=":", zorder=0)
    ax.set_xticks(x, NOISE_LABELS)
    ax.set_ylabel("Intent-accuracy gain (pp)")
    ax.set_xlim(-0.18, 2.18)
    ax.set_ylim(-12, 38)
    ax.set_yticks(np.arange(-10, 36, 5))
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2,
              frameon=False, handlelength=2.0, columnspacing=0.9)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.17, top=0.86)

    metadata = {
        "Title": "Noise sensitivity of the optimized-layout intent-accuracy effect",
        "Subject": "Optimized minus random intent accuracy under low, medium, and high noise",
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
