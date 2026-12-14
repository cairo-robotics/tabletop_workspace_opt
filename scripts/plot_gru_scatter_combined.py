#!/usr/bin/env python3
"""Create the horizontal two-panel frozen-GRU geometry-transfer figure."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NAMED = (
    ("naive_two_rows", "Two-row baseline", "#8B96A3"),
    ("current_optimized", "Trajectory-margin", "#1976A3"),
    ("general_observability", r"$J_{\mathrm{obs}}$-selected", "#D47A32"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-metrics", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--output-stem", required=True)
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.layout_metrics, encoding="utf-8")))
    for row in rows:
        for field in (
            "J_obs_mean_nearest_angle_deg", "intent_correct_at_commit",
            "first_correct_confident_sec_capped",
        ):
            row[field] = float(row[field])
    analysis = json.load(open(args.analysis, encoding="utf-8"))
    heldout = [row for row in rows if row["layout_group"] == "heldout_random"]
    named = {row["layout_id"]: row for row in rows if row["layout_group"] == "named"}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.4,
        "axes.labelsize": 7.4,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85))
    panels = (
        (axes[0], "intent_correct_at_commit", 100.0,
         "(a) Commit intent accuracy", "Commit accuracy (%)"),
        (axes[1], "first_correct_confident_sec_capped", 1.0,
         "(b) First correct confidence", "Capped FCC time (s)"),
    )
    for axis, metric, scale, title, ylabel in panels:
        axis.scatter(
            [row["J_obs_mean_nearest_angle_deg"] for row in heldout],
            [scale * row[metric] for row in heldout],
            s=20, color="#7B8794", edgecolor="white", linewidth=0.4,
            alpha=0.82, label="Held-out random", zorder=2)
        for layout_id, label, color in NAMED:
            row = named[layout_id]
            axis.scatter(
                row["J_obs_mean_nearest_angle_deg"], scale * row[metric],
                s=75, marker="*", color=color, edgecolor="white",
                linewidth=0.55, label=label, zorder=4)
        correlation = analysis["correlations"][metric]
        axis.set_title(
            "{}\n$\\rho={:.3f}$, 95% CI $[{:.3f},{:.3f}]$".format(
                title, correlation["spearman_rho"],
                correlation["ci95_low"], correlation["ci95_high"]),
            pad=4)
        axis.set_xlabel(r"$J_{\mathrm{obs}}$: mean nearest angle (deg)")
        axis.set_ylabel(ylabel)
        axis.grid(color="#D0D0D0", linewidth=0.5, alpha=0.75)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01), columnspacing=1.0,
               handletextpad=0.35)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.76,
                        wspace=0.25)

    output_stem = Path(args.output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Title": "Geometry observability versus frozen GRU intent inference",
        "Subject": "Combined held-out layout scatter plots",
    }
    fig.savefig(output_stem.with_suffix(".png"), dpi=600,
                bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight",
                metadata=metadata)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight",
                metadata={"Title": metadata["Title"],
                          "Description": metadata["Subject"]})
    plt.close(fig)

    print(output_stem.with_suffix(".png"))
    print(output_stem.with_suffix(".pdf"))
    print(output_stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
