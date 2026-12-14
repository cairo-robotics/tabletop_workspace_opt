#!/usr/bin/env python3
"""Bootstrap and visualize descriptor transfer across sandwich and breakfast tasks."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
BREAKFAST = ROOT / "results" / "breakfast_descriptor_transfer_v1" / "layout_results.csv"
SANDWICH = ROOT / "results" / "task_geometry_descriptor_transfer_v1" / "descriptor_correlations.csv"
OUT = ROOT / "results" / "cross_task_descriptor_summary_v1"
DESCRIPTORS = ("J_obs", "J_task", "J_sep")
COLORS = {"J_obs": "#4477AA", "J_task": "#228833", "J_sep": "#CC6677"}


def bootstrap_spearman(x, y, rng, iterations=5000):
    x, y = np.asarray(x), np.asarray(y)
    rho = float(spearmanr(x, y).statistic)
    estimates = []
    while len(estimates) < iterations:
        index = rng.integers(0, len(x), len(x))
        value = spearmanr(x[index], y[index]).statistic
        if np.isfinite(value):
            estimates.append(value)
    low, high = np.percentile(estimates, (2.5, 97.5))
    return rho, float(low), float(high)


def bootstrap_difference(x_a, x_b, y, rng, flip=False, iterations=5000):
    x_a, x_b, y = np.asarray(x_a), np.asarray(x_b), np.asarray(y)
    sign = -1.0 if flip else 1.0
    observed = sign * (spearmanr(x_a, y).statistic - spearmanr(x_b, y).statistic)
    estimates = []
    while len(estimates) < iterations:
        index = rng.integers(0, len(y), len(y))
        delta = sign * (spearmanr(x_a[index], y[index]).statistic
                        - spearmanr(x_b[index], y[index]).statistic)
        if np.isfinite(delta):
            estimates.append(delta)
    low, high = np.percentile(estimates, (2.5, 97.5))
    return float(observed), float(low), float(high)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(BREAKFAST)
    random = data[data.layout_id.str.startswith("breakfast_random")].copy()
    baseline = data[data.layout_id == "breakfast_arc_baseline"].iloc[0]
    rng = np.random.default_rng(20261118)
    rows = []
    for descriptor in DESCRIPTORS:
        for policy, label in (("bayesian", "MAP"), ("pomdp", "QMDP")):
            for metric, pretty in (("intent_correct", "accuracy"), ("fcc", "FCC"),
                                   ("wrong_confident_fraction", "wrong-confident")):
                column = f"{policy}_{metric}"
                rho, low, high = bootstrap_spearman(random[descriptor], random[column], rng)
                rows.append({"task": "Breakfast", "condition": f"{label} {pretty}",
                             "descriptor": descriptor, "rho": rho,
                             "ci95_low": low, "ci95_high": high, "n": len(random)})
    with (OUT / "breakfast_correlations_bootstrap.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    percentiles = []
    for descriptor in DESCRIPTORS:
        percentiles.append({"quantity": descriptor, "value": baseline[descriptor],
                            "percentile_high_is_good": 100 * np.mean(random[descriptor] <= baseline[descriptor])})
    for policy, label in (("bayesian", "MAP"), ("pomdp", "QMDP")):
        for metric, direction in (("intent_correct", "high"), ("fcc", "low"),
                                  ("wrong_confident_fraction", "low")):
            column = f"{policy}_{metric}"
            if direction == "high":
                percentile = 100 * np.mean(random[column] <= baseline[column])
            else:
                percentile = 100 * np.mean(random[column] >= baseline[column])
            percentiles.append({"quantity": f"{label} {metric}", "value": baseline[column],
                                "percentile_high_is_good": percentile})
    pd.DataFrame(percentiles).to_csv(OUT / "breakfast_baseline_percentiles.csv", index=False)

    differences = []
    for policy, label in (("bayesian", "MAP"), ("pomdp", "QMDP")):
        for metric, pretty in (("intent_correct", "accuracy"), ("fcc", "FCC")):
            column = f"{policy}_{metric}"
            for comparator in ("J_obs", "J_sep"):
                delta, low, high = bootstrap_difference(
                    random.J_task, random[comparator], random[column], rng, flip=(metric == "fcc"))
                differences.append({"condition": f"{label} {pretty}",
                                    "contrast": f"J_task - {comparator}",
                                    "performance_aligned_delta_rho": delta,
                                    "ci95_low": low, "ci95_high": high})
    pd.DataFrame(differences).to_csv(OUT / "breakfast_descriptor_correlation_differences.csv", index=False)

    sandwich = pd.read_csv(SANDWICH)
    mapping = {"J_obs_mean_nearest_angle_deg": "J_obs",
               "J_task_lower_cvar_command_sep": "J_task",
               "J_sep_worst_slack": "J_sep"}
    selected = {
        "bayesian_intent_correct": "Sandwich MAP accuracy",
        "bayesian_first_correct_confident_sec_capped": "Sandwich MAP FCC",
        "pomdp_intent_correct": "Sandwich QMDP accuracy",
        "pomdp_first_correct_confident_sec_capped": "Sandwich QMDP FCC",
    }
    combined = []
    for _, row in sandwich.iterrows():
        if row.evaluation in selected and row.descriptor in mapping:
            combined.append({"condition": selected[row.evaluation], "descriptor": mapping[row.descriptor],
                             "rho": row.rho})
    for row in rows:
        if row["condition"] in ("MAP accuracy", "MAP FCC", "QMDP accuracy", "QMDP FCC"):
            combined.append({"condition": f"Breakfast {row['condition']}",
                             "descriptor": row["descriptor"], "rho": row["rho"]})
    table = pd.DataFrame(combined).pivot(index="descriptor", columns="condition", values="rho")
    order = [f"{task} {condition}" for task in ("Sandwich", "Breakfast")
             for condition in ("MAP accuracy", "MAP FCC", "QMDP accuracy", "QMDP FCC")]
    table = table.reindex(index=DESCRIPTORS, columns=order)
    table.to_csv(OUT / "cross_task_primary_correlations.csv")
    fig, ax = plt.subplots(figsize=(11.2, 3.25))
    image = ax.imshow(table.to_numpy(), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    for row_index in range(table.shape[0]):
        for column_index in range(table.shape[1]):
            value = table.iloc[row_index, column_index]
            color = "white" if abs(value) > .55 else "black"
            ax.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", color=color)
    ax.set_yticks(range(len(table.index)), labels=table.index)
    ax.set_xticks(range(len(table.columns)))
    colorbar = fig.colorbar(image, ax=ax, pad=.015)
    colorbar.set_label("Spearman $\\rho$")
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_xticklabels([label.replace(" ", "\n", 1) for label in order], rotation=0)
    fig.tight_layout()
    fig.savefig(OUT / "cross_task_descriptor_heatmap.png", dpi=300)
    fig.savefig(OUT / "cross_task_descriptor_heatmap.pdf")
    plt.close(fig)

    aligned = table.copy()
    for column in aligned.columns:
        if column.endswith("FCC"):
            aligned[column] *= -1
    aligned.to_csv(OUT / "cross_task_performance_aligned_correlations.csv")
    fig, ax = plt.subplots(figsize=(11.2, 3.25))
    image = ax.imshow(aligned.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    for row_index in range(aligned.shape[0]):
        for column_index in range(aligned.shape[1]):
            value = aligned.iloc[row_index, column_index]
            color = "white" if value > .62 else "black"
            ax.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", color=color)
    ax.set_yticks(range(len(aligned.index)), labels=aligned.index)
    ax.set_xticks(range(len(aligned.columns)))
    ax.set_xticklabels([label.replace(" ", "\n", 1) for label in order], rotation=0)
    ax.tick_params(axis="both", labelsize=9)
    ax.set_xlabel(""); ax.set_ylabel("")
    colorbar = fig.colorbar(image, ax=ax, pad=.015)
    colorbar.set_label("Performance-aligned Spearman $\\rho$", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cross_task_descriptor_heatmap_aligned.png", dpi=300)
    fig.savefig(OUT / "cross_task_descriptor_heatmap_aligned.pdf")
    plt.close(fig)

    # Publication-oriented unified comparison with uncertainty. For FCC, reverse
    # the coefficient and CI signs so larger values always mean better prediction.
    forest_rows = []
    for _, row in sandwich.iterrows():
        if row.evaluation in selected and row.descriptor in mapping:
            condition = selected[row.evaluation]
            is_fcc = condition.endswith("FCC")
            forest_rows.append({
                "task": "Sandwich", "condition": condition.replace("Sandwich ", ""),
                "descriptor": mapping[row.descriptor],
                "aligned_rho": -row.rho if is_fcc else row.rho,
                "ci95_low": -row.ci95_high if is_fcc else row.ci95_low,
                "ci95_high": -row.ci95_low if is_fcc else row.ci95_high,
            })
    for row in rows:
        if row["condition"] in ("MAP accuracy", "MAP FCC", "QMDP accuracy", "QMDP FCC"):
            is_fcc = row["condition"].endswith("FCC")
            forest_rows.append({
                "task": "Breakfast", "condition": row["condition"],
                "descriptor": row["descriptor"],
                "aligned_rho": -row["rho"] if is_fcc else row["rho"],
                "ci95_low": -row["ci95_high"] if is_fcc else row["ci95_low"],
                "ci95_high": -row["ci95_low"] if is_fcc else row["ci95_high"],
            })
    forest = pd.DataFrame(forest_rows)
    forest.to_csv(OUT / "cross_task_transfer_with_ci.csv", index=False)
    conditions = ("MAP accuracy", "MAP FCC", "QMDP accuracy", "QMDP FCC")
    offsets = {"J_obs": -.20, "J_task": 0.0, "J_sep": .20}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), sharex=True, sharey=True)
    for ax, task in zip(axes, ("Sandwich", "Breakfast")):
        task_rows = forest[forest.task == task]
        for descriptor in DESCRIPTORS:
            subset = task_rows[task_rows.descriptor == descriptor].set_index("condition").loc[list(conditions)]
            y = np.arange(len(conditions)) + offsets[descriptor]
            x = subset.aligned_rho.to_numpy()
            low = subset.ci95_low.to_numpy(); high = subset.ci95_high.to_numpy()
            ax.errorbar(x, y, xerr=np.vstack((x - low, high - x)), fmt="o",
                        markersize=5, capsize=2.5, linewidth=1.25,
                        color=COLORS[descriptor], label=descriptor)
        ax.axvline(0, color="#777777", linewidth=.8)
        ax.set_title(task, fontsize=11, weight="bold")
        ax.set_yticks(range(len(conditions)), labels=conditions)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=.22)
        ax.set_xlim(-.15, 1.02)
        ax.set_xlabel("Performance-aligned Spearman $\\rho$")
    handles, labels = axes[1].get_legend_handles_labels()
    display_labels = {"J_obs": "Jₒᵦₛ", "J_task": "Jₜₐₛₖ", "J_sep": "Jₛₑₚ"}
    fig.legend(handles, [display_labels[label] for label in labels], title="Descriptor",
               frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=3)
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(OUT / "cross_task_transfer_forest.png", dpi=300)
    fig.savefig(OUT / "cross_task_transfer_forest.pdf")
    plt.close(fig)

    # Compact IEEE two-column variant. Keep the full version above for reports,
    # but use this shorter figure in the paper to reduce float pressure.
    plt.rcParams.update({
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.65), sharex=True, sharey=True)
    for ax, task in zip(axes, ("Sandwich", "Breakfast")):
        task_rows = forest[forest.task == task]
        for descriptor in DESCRIPTORS:
            subset = task_rows[task_rows.descriptor == descriptor].set_index("condition").loc[list(conditions)]
            y = np.arange(len(conditions)) + offsets[descriptor]
            x = subset.aligned_rho.to_numpy()
            low = subset.ci95_low.to_numpy(); high = subset.ci95_high.to_numpy()
            ax.errorbar(x, y, xerr=np.vstack((x - low, high - x)), fmt="o",
                        markersize=3.6, capsize=1.8, linewidth=.85,
                        color=COLORS[descriptor], label=descriptor)
        ax.axvline(0, color="#777777", linewidth=.55)
        ax.set_title(task, weight="bold", pad=3)
        ax.set_yticks(range(len(conditions)), labels=conditions)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=.18, linewidth=.45)
        ax.set_xlim(-.15, 1.02)
        ax.set_xlabel("Performance-aligned Spearman $\\rho$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[1].get_legend_handles_labels()
    display_labels = {"J_obs": r"$J_{obs}$", "J_task": r"$J_{task}$", "J_sep": r"$J_{sep}$"}
    fig.legend(handles, [display_labels[label] for label in labels],
               frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=3,
               columnspacing=1.2, handletextpad=.35)
    fig.subplots_adjust(left=.14, right=.995, bottom=.18, top=.78, wspace=.10)
    fig.savefig(OUT / "cross_task_transfer_forest_compact.pdf", bbox_inches="tight")
    fig.savefig(OUT / "cross_task_transfer_forest_compact.png", dpi=450,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Flat paper variant: evaluation conditions on x, correlations on y.
    # This preserves all estimates/CIs without spending four vertical rows.
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 1.78), sharey=True)
    x_base = np.arange(len(conditions), dtype=float)
    x_offsets = {"J_obs": -.16, "J_task": 0.0, "J_sep": .16}
    markers = {"J_obs": "o", "J_task": "s", "J_sep": "^"}
    for ax, task in zip(axes, ("Sandwich", "Breakfast")):
        task_rows = forest[forest.task == task]
        for descriptor in DESCRIPTORS:
            subset = task_rows[task_rows.descriptor == descriptor].set_index("condition").loc[list(conditions)]
            x = x_base + x_offsets[descriptor]
            y = subset.aligned_rho.to_numpy()
            low = subset.ci95_low.to_numpy(); high = subset.ci95_high.to_numpy()
            ax.errorbar(x, y, yerr=np.vstack((y - low, high - y)),
                        fmt=markers[descriptor], markersize=3.7, capsize=1.8,
                        linewidth=.85, color=COLORS[descriptor], label=descriptor)
        ax.axhline(0, color="#777777", linewidth=.55)
        ax.set_title(task, weight="bold", pad=2)
        ax.set_xticks(x_base, labels=("MAP\naccuracy", "MAP\nFCC",
                                     "QMDP\naccuracy", "QMDP\nFCC"))
        ax.set_ylim(-.15, 1.02)
        ax.grid(axis="y", alpha=.20, linewidth=.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Aligned Spearman $\\rho$")
    handles, labels = axes[1].get_legend_handles_labels()
    display_labels = {"J_obs": r"$J_{obs}$", "J_task": r"$J_{task}$", "J_sep": r"$J_{sep}$"}
    fig.legend(handles, [display_labels[label] for label in labels], frameon=False,
               loc="upper center", bbox_to_anchor=(.5, .995), ncol=3,
               columnspacing=1.15, handletextpad=.3)
    fig.subplots_adjust(left=.095, right=.995, bottom=.28, top=.77, wspace=.10)
    fig.savefig(OUT / "cross_task_transfer_flat.pdf", bbox_inches="tight")
    fig.savefig(OUT / "cross_task_transfer_flat.png", dpi=450,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2), sharex="col")
    metric_columns = (("bayesian_intent_correct", "MAP accuracy"),
                      ("bayesian_fcc", "MAP FCC (s)"),
                      ("pomdp_fcc", "QMDP FCC (s)"))
    for row_index, descriptor in enumerate(("J_obs", "J_task")):
        for ax, (metric, label) in zip(axes[row_index], metric_columns):
            ax.scatter(random[descriptor], random[metric], s=14, alpha=.62,
                       color=COLORS[descriptor], edgecolor="none")
            rho = spearmanr(random[descriptor], random[metric]).statistic
            ax.text(.04, .94, f"$\\rho={rho:.2f}$", transform=ax.transAxes, va="top")
            ax.set_ylabel(label if ax is axes[row_index, 0] else "")
            if row_index == 1:
                ax.set_xlabel(descriptor)
            ax.grid(alpha=.18)
    fig.tight_layout()
    fig.savefig(OUT / "breakfast_descriptor_scatter.png", dpi=300)
    fig.savefig(OUT / "breakfast_descriptor_scatter.pdf")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
