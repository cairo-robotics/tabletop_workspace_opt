#!/usr/bin/env python3
"""Create a compact main-paper figure for J_task layout screening transfer."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/cross_optimization_transfer_v2/topk_sweep_jtask"
INPUT = RESULT_DIR / "topk_highlighted.csv"
OUTPUT_STEM = RESULT_DIR / "jtask_screening_transfer_compact"
OUTPUT_STEM_SINGLE = RESULT_DIR / "jtask_screening_transfer_single_column"


def metric_values(data, controller, metric, ks):
    rows = data[
        (data["selector"] == "task_observability")
        & (data["evaluation_policy"] == controller)
        & (data["metric"] == metric)
    ].set_index("k")
    return rows.loc[ks, "mean"].to_numpy()


def main():
    data = pd.read_csv(INPUT)
    ks = [5, 10, 25]

    controllers = {
        "bayesian": {"label": "Boltzmann/MAP", "color": "#D55E00", "marker": "o"},
        "pomdp": {"label": "POMDP/QMDP", "color": "#0072B2", "marker": "s"},
    }

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.4,
            "legend.fontsize": 7.7,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.15))

    for controller, style in controllers.items():
        full_acc = metric_values(data, controller, "intent_correct", [100])[0]
        topk_acc = metric_values(data, controller, "intent_correct", ks)
        acc_gain_pp = 100.0 * (topk_acc - full_acc)

        full_fcc = metric_values(
            data, controller, "first_correct_confident_sec_capped", [100]
        )[0]
        topk_fcc = metric_values(
            data, controller, "first_correct_confident_sec_capped", ks
        )
        fcc_reduction = full_fcc - topk_fcc

        common = dict(
            color=style["color"],
            marker=style["marker"],
            linewidth=1.55,
            markersize=4.6,
            markeredgewidth=0.6,
            label=style["label"],
        )
        axes[0].plot(ks, acc_gain_pp, **common)
        axes[1].plot(ks, fcc_reduction, **common)

    titles = [
        "(a) Intent-accuracy gain",
        "(b) Earlier correct confidence",
    ]
    ylabels = [
        r"Accuracy gain (pp)",
        r"FCC reduction (s)",
    ]

    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.axhline(0.0, color="#777777", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_title(title, fontweight="bold", pad=5)
        ax.set_xlabel(r"Top-$k$ layouts ranked by $J_{\mathrm{task}}$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ks)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylim(0.0, 4.2)
    axes[1].set_ylim(0.0, 2.3)
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.8)

    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.24, top=0.86, wspace=0.32)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            OUTPUT_STEM.with_suffix(f".{suffix}"),
            dpi=400 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.025,
        )
    plt.close(fig)

    # IEEE single-column variant: stack the two outcomes vertically.
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.15), sharex=True)

    for controller, style in controllers.items():
        full_acc = metric_values(data, controller, "intent_correct", [100])[0]
        topk_acc = metric_values(data, controller, "intent_correct", ks)
        acc_gain_pp = 100.0 * (topk_acc - full_acc)

        full_fcc = metric_values(
            data, controller, "first_correct_confident_sec_capped", [100]
        )[0]
        topk_fcc = metric_values(
            data, controller, "first_correct_confident_sec_capped", ks
        )
        fcc_reduction = full_fcc - topk_fcc

        common = dict(
            color=style["color"],
            marker=style["marker"],
            linewidth=1.45,
            markersize=4.2,
            markeredgewidth=0.55,
            label=style["label"],
        )
        axes[0].plot(ks, acc_gain_pp, **common)
        axes[1].plot(ks, fcc_reduction, **common)

    titles = ["(a) Intent-accuracy gain", "(b) Earlier correct confidence"]
    ylabels = ["Accuracy gain (pp)", "FCC reduction (s)"]
    limits = [(0.0, 4.2), (0.0, 2.3)]

    for ax, title, ylabel, ylim in zip(axes, titles, ylabels, limits):
        ax.axhline(0.0, color="#777777", linewidth=0.75, linestyle="--", zorder=0)
        ax.set_title(title, fontweight="bold", pad=4)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xticks(ks)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(frameon=False, loc="upper right", handlelength=1.6)
    axes[1].set_xlabel(r"Top-$k$ layouts ranked by $J_{\mathrm{task}}$")

    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.13, top=0.95, hspace=0.42)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            OUTPUT_STEM_SINGLE.with_suffix(f".{suffix}"),
            dpi=400 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.025,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
