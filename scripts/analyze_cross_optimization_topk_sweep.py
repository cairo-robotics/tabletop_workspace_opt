#!/usr/bin/env python3
"""Evaluate cross-controller layout transfer over the full top-k range.

Layout ranking uses the selection repetitions only.  Performance curves use
the disjoint evaluation repetitions.  Pointwise confidence intervals are
reported at a small set of highlighted k values to avoid treating the nested
top-k sets as independent hypothesis tests.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICIES = ("bayesian", "pomdp")
SELECTORS = ("general_observability", "bayesian", "pomdp")
METRICS = ("intent_correct", "first_correct_confident_sec_capped")
SELECTOR_LABELS = {
    "general_observability": r"$J_{\mathrm{obs}}$-selected",
    "task_observability": r"$J_{\mathrm{task}}$-selected",
    "bayesian": "MAP-selected",
    "pomdp": "QMDP-selected",
}
POLICY_LABELS = {"bayesian": "Boltzmann/MAP", "pomdp": "POMDP/QMDP"}
COLORS = {
    "general_observability": "#6B6B6B",
    "task_observability": "#228833",
    "bayesian": "#D55E00",
    "pomdp": "#0072B2",
}
LINESTYLES = {
    "general_observability": ":",
    "task_observability": ":",
    "bayesian": "-",
    "pomdp": "--",
}
MARKERS = {"general_observability": "^", "bayesian": "o", "pomdp": "s"}
MARKERS["task_observability"] = "^"


def truth(value):
    return 1.0 if str(value).lower() == "true" else 0.0


def score(rows):
    return (
        float(np.mean([row["intent_correct"] for row in rows])),
        -float(np.mean([row["first_correct_confident_sec_capped"] for row in rows])),
        -float(np.mean([row["wrong_confident_fraction"] for row in rows])),
    )


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman(first, second):
    return float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])


def episode_bootstrap_means(layout_ids, episode_values, rng, samples):
    """Precompute one within-layout episode-bootstrap mean per replicate."""
    result = np.empty((samples, len(layout_ids)), dtype=float)
    for column, layout_id in enumerate(layout_ids):
        values = np.asarray(episode_values[layout_id], dtype=float)
        indices = rng.integers(0, len(values), size=(samples, len(values)))
        result[:, column] = values[indices].mean(axis=1)
    return result


def bootstrap_interval(selected_ids, layout_index, boot_episode_means, rng):
    """Hierarchically resample layouts and episodes within each layout."""
    samples = boot_episode_means.shape[0]
    selected_columns = np.asarray([layout_index[item] for item in selected_ids], dtype=int)
    if len(selected_columns) == 1:
        estimates = boot_episode_means[:, selected_columns[0]]
    else:
        sampled_within_set = rng.integers(
            0, len(selected_columns), size=(samples, len(selected_columns)))
        sampled_columns = selected_columns[sampled_within_set]
        sample_rows = np.arange(samples)[:, None]
        estimates = boot_episode_means[sample_rows, sampled_columns].mean(axis=1)
    return {
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
        "bootstrap_unit": "layout_then_episode_hierarchical",
    }


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight",
                metadata={"Title": "Top-k cross-controller layout transfer"})
    fig.savefig(stem.with_suffix(".png"), dpi=450, bbox_inches="tight",
                facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight",
                metadata={"Title": "Top-k cross-controller layout transfer"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--observability-json", required=True)
    parser.add_argument(
        "--task-descriptors-csv",
        help=("If supplied, replace the J_obs geometry selector with the "
              "J_task_lower_cvar_command_sep ranking from this CSV."))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection-repetitions", default="0,1,2,3")
    parser.add_argument("--evaluation-repetitions", default="4,5,6,7")
    parser.add_argument("--highlight-k", default="1,5,10,25,100")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026111601)
    args = parser.parse_args()

    selection_reps = {int(value) for value in args.selection_repetitions.split(",")}
    evaluation_reps = {int(value) for value in args.evaluation_repetitions.split(",")}
    if selection_reps & evaluation_reps:
        raise ValueError("selection and evaluation repetitions must be disjoint")

    rows = list(csv.DictReader(open(args.episodes, encoding="utf-8")))
    for row in rows:
        row["repetition"] = int(row["repetition"])
        row["intent_correct"] = truth(row["intent_correct"])
        row["first_correct_confident_sec_capped"] = float(
            row["first_correct_confident_sec_capped"])
        row["wrong_confident_fraction"] = float(row["wrong_confident_fraction"])
    layout_ids = sorted({row["layout_id"] for row in rows})
    layout_count = len(layout_ids)
    if layout_count != 100:
        raise RuntimeError("expected 100 candidate layouts, found {}".format(layout_count))

    highlight_k = sorted({int(value) for value in args.highlight_k.split(",")})
    if highlight_k[0] < 1 or highlight_k[-1] > layout_count:
        raise ValueError("highlight k values must lie in [1, layout_count]")

    selectors = (("task_observability", "bayesian", "pomdp")
                 if args.task_descriptors_csv else SELECTORS)
    selection_scores = {policy: {} for policy in POLICIES}
    rankings = {}
    for policy in POLICIES:
        for layout_id in layout_ids:
            subset = [row for row in rows if row["policy"] == policy
                      and row["layout_id"] == layout_id
                      and row["repetition"] in selection_reps]
            selection_scores[policy][layout_id] = score(subset)
        rankings[policy] = sorted(
            layout_ids, key=lambda item: selection_scores[policy][item], reverse=True)

    if args.task_descriptors_csv:
        descriptor_rows = list(csv.DictReader(open(args.task_descriptors_csv, encoding="utf-8")))
        geometry = {
            row["layout_id"]: float(row["J_task_lower_cvar_command_sep"])
            for row in descriptor_rows if row["layout_id"] in layout_ids
        }
        geometry_selector = "task_observability"
    else:
        observability = json.load(open(args.observability_json, encoding="utf-8"))
        geometry = {
            row["layout_id"]: float(row["mean_target_min_angle_deg"])
            for row in observability["layouts"] if row["layout_id"] in layout_ids
        }
        geometry_selector = "general_observability"
    if set(geometry) != set(layout_ids):
        raise RuntimeError("geometry descriptor file does not cover the 100 evaluated layouts")
    rankings[geometry_selector] = sorted(
        layout_ids, key=lambda item: geometry[item], reverse=True)

    episode_values = {
        policy: {metric: defaultdict(list) for metric in METRICS}
        for policy in POLICIES
    }
    for row in rows:
        if row["repetition"] not in evaluation_reps:
            continue
        for metric in METRICS:
            episode_values[row["policy"]][metric][row["layout_id"]].append(
                float(row[metric]))

    per_layout_means = {
        policy: {
            metric: {
                layout_id: float(np.mean(episode_values[policy][metric][layout_id]))
                for layout_id in layout_ids
            } for metric in METRICS
        } for policy in POLICIES
    }

    rng = np.random.default_rng(args.seed)
    layout_index = {layout_id: index for index, layout_id in enumerate(layout_ids)}
    boot_episode_means = {
        policy: {
            metric: episode_bootstrap_means(
                layout_ids, episode_values[policy][metric], rng,
                args.bootstrap_samples)
            for metric in METRICS
        } for policy in POLICIES
    }

    curves = {selector: {policy: {metric: [] for metric in METRICS}
                         for policy in POLICIES} for selector in selectors}
    for selector in selectors:
        ordered = rankings[selector]
        for policy in POLICIES:
            for metric in METRICS:
                values = np.asarray([
                    per_layout_means[policy][metric][layout_id] for layout_id in ordered
                ], dtype=float)
                cumulative = np.cumsum(values) / np.arange(1, layout_count + 1)
                curves[selector][policy][metric] = cumulative.tolist()

    highlighted = []
    for k in highlight_k:
        for selector in selectors:
            selected_ids = rankings[selector][:k]
            for policy in POLICIES:
                for metric in METRICS:
                    mean = curves[selector][policy][metric][k - 1]
                    interval = bootstrap_interval(
                        selected_ids, layout_index,
                        boot_episode_means[policy][metric], rng)
                    highlighted.append({
                        "k": k,
                        "selector": selector,
                        "evaluation_policy": policy,
                        "metric": metric,
                        "mean": float(mean),
                        **interval,
                    })

    overlaps = {}
    pairs = (
        ("bayesian", "pomdp"),
        (geometry_selector, "bayesian"),
        (geometry_selector, "pomdp"),
    )
    for first, second in pairs:
        key = first + "__" + second
        overlaps[key] = [
            len(set(rankings[first][:k]) & set(rankings[second][:k])) / float(k)
            for k in range(1, layout_count + 1)
        ]

    bayesian_scores = [selection_scores["bayesian"][item][0] for item in layout_ids]
    pomdp_scores = [selection_scores["pomdp"][item][0] for item in layout_ids]
    report = {
        "schema_version": 1,
        "analysis": "top-k sweep with disjoint selection and evaluation repetitions",
        "layout_count": layout_count,
        "selection_repetitions": sorted(selection_reps),
        "evaluation_repetitions": sorted(evaluation_reps),
        "highlight_k": highlight_k,
        "geometry_selector": geometry_selector,
        "geometry_descriptor": ("J_task_lower_cvar_command_sep"
                                if args.task_descriptors_csv
                                else "mean_target_min_angle_deg"),
        "selection_rule": [
            "maximize intent correctness",
            "then minimize first-correct-confidence time (failure capped)",
            "then minimize wrong-confident fraction",
        ],
        "rank_spearman_map_vs_qmdp_intent": spearman(
            bayesian_scores, pomdp_scores),
        "rankings": rankings,
        "curves": curves,
        "highlighted_statistics": highlighted,
        "top_k_overlap_fraction": overlaps,
        "ci_note": (
            "Hierarchical intervals resample selected layout clusters and held-out "
            "episodes within layouts. At k=1 the sole layout is fixed and only its "
            "episodes are resampled. Nested k values are a sensitivity analysis, "
            "not independent tests."
        ),
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "topk_sweep.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    with open(output_dir / "topk_highlighted.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(highlighted[0]))
        writer.writeheader()
        writer.writerows(highlighted)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.45), sharex=True)
    ks = np.arange(1, layout_count + 1)
    for column, policy in enumerate(POLICIES):
        for row_index, (metric, ylabel, scale) in enumerate((
            ("intent_correct", "Intent correctness (%)", 100.0),
            ("first_correct_confident_sec_capped", "Capped FCC time (s)", 1.0),
        )):
            ax = axes[row_index, column]
            all_layout_mean = float(np.mean([
                per_layout_means[policy][metric][item] for item in layout_ids])) * scale
            ax.axhline(all_layout_mean, color="#999999", linestyle="-.",
                       linewidth=0.9, label="All-layout mean")
            for selector in selectors:
                values = np.asarray(curves[selector][policy][metric]) * scale
                ax.plot(ks, values, color=COLORS[selector],
                        linestyle=LINESTYLES[selector], linewidth=1.35,
                        label=SELECTOR_LABELS[selector])
                marked = [item for item in highlighted
                          if item["selector"] == selector
                          and item["evaluation_policy"] == policy
                          and item["metric"] == metric]
                mx = np.asarray([item["k"] for item in marked])
                my = np.asarray([item["mean"] for item in marked]) * scale
                low = np.asarray([item["ci95_low"] for item in marked]) * scale
                high = np.asarray([item["ci95_high"] for item in marked]) * scale
                ax.errorbar(mx, my, yerr=np.vstack((my - low, high - my)),
                            fmt=MARKERS[selector], color=COLORS[selector],
                            markersize=3.2, markeredgecolor="white",
                            markeredgewidth=0.35, elinewidth=0.7, capsize=1.8,
                            linestyle="none", zorder=4)
            ax.set_xscale("log")
            ax.set_xticks(highlight_k, [str(value) for value in highlight_k])
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.grid(axis="y", color="#D0D0D0", linewidth=0.5, alpha=0.8)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if column == 0:
                ax.set_ylabel(ylabel)
            if row_index == 0:
                ax.set_title(POLICY_LABELS[policy] + " evaluation", fontweight="bold")
            if row_index == 1:
                ax.set_xlabel("Top-$k$ selected layouts")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01), columnspacing=0.9, handlelength=2.0)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.12, top=0.89,
                        wspace=0.19, hspace=0.18)
    save_figure(fig, output_dir / "topk_transfer_sweep")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    overlap_styles = (
        ("bayesian__pomdp", "MAP–QMDP", "#7A3E9D", "-"),
        (geometry_selector + "__bayesian", SELECTOR_LABELS[geometry_selector].replace("-selected", "") + "–MAP", "#D55E00", "--"),
        (geometry_selector + "__pomdp", SELECTOR_LABELS[geometry_selector].replace("-selected", "") + "–QMDP", "#0072B2", ":"),
    )
    for key, label, color, linestyle in overlap_styles:
        ax.plot(ks, overlaps[key], label=label, color=color,
                linestyle=linestyle, linewidth=1.35)
    ax.plot(ks, ks / float(layout_count), label="Random expectation",
            color="#888888", linestyle="-.", linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xticks(highlight_k, [str(value) for value in highlight_k])
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Top-$k$ selected layouts")
    ax.set_ylabel("Top-$k$ overlap fraction")
    ax.set_ylim(-0.02, 1.03)
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.97)
    save_figure(fig, output_dir / "topk_overlap_sweep")
    plt.close(fig)

    table_rows = []
    for k in highlight_k:
        row = {"k": k}
        for selector in selectors:
            for policy in POLICIES:
                for metric in METRICS:
                    item = next(value for value in highlighted
                                if value["k"] == k
                                and value["selector"] == selector
                                and value["evaluation_policy"] == policy
                                and value["metric"] == metric)
                    short_metric = "intent" if metric == "intent_correct" else "fcc"
                    prefix = "{}_{}_{}".format(selector, policy, short_metric)
                    row[prefix] = item["mean"]
                    row[prefix + "_ci95"] = [item["ci95_low"], item["ci95_high"]]
        table_rows.append(row)

    summary = [
        "# Top-k cross-controller transfer sweep", "",
        "Selection uses repetitions 0–3; evaluation uses disjoint repetitions 4–7.",
        "Curves cover every k from 1 to 100. Highlighted intervals are descriptive",
        "sensitivity intervals because top-k sets are nested, not independent tests.", "",
        "## Highlighted intent correctness (%)", "",
        "| k | Selector | MAP eval. | QMDP eval. |", "|---:|---|---:|---:|",
    ]
    for k in highlight_k:
        for selector in selectors:
            values = []
            for policy in POLICIES:
                item = next(value for value in highlighted
                            if value["k"] == k and value["selector"] == selector
                            and value["evaluation_policy"] == policy
                            and value["metric"] == "intent_correct")
                values.append("{:.1f} [{:.1f}, {:.1f}]".format(
                    100 * item["mean"], 100 * item["ci95_low"],
                    100 * item["ci95_high"]))
            summary.append("| {} | {} | {} | {} |".format(
                k, SELECTOR_LABELS[selector].replace("$", ""), values[0], values[1]))
    summary.extend(["", "## Highlighted failure-capped FCC time (s)", "",
                    "| k | Selector | MAP eval. | QMDP eval. |",
                    "|---:|---|---:|---:|"])
    for k in highlight_k:
        for selector in selectors:
            values = []
            for policy in POLICIES:
                item = next(value for value in highlighted
                            if value["k"] == k and value["selector"] == selector
                            and value["evaluation_policy"] == policy
                            and value["metric"] == "first_correct_confident_sec_capped")
                values.append("{:.2f} [{:.2f}, {:.2f}]".format(
                    item["mean"], item["ci95_low"], item["ci95_high"]))
            summary.append("| {} | {} | {} | {} |".format(
                k, SELECTOR_LABELS[selector].replace("$", ""), values[0], values[1]))
    summary.extend(["", "## MAP–QMDP top-k overlap", "",
                    "| k | Shared layouts | Overlap fraction | Random expectation |",
                    "|---:|---:|---:|---:|"])
    for k in highlight_k:
        fraction = overlaps["bayesian__pomdp"][k - 1]
        summary.append("| {} | {} | {:.2f} | {:.2f} |".format(
            k, int(round(fraction * k)), fraction, k / float(layout_count)))
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print(json.dumps({
        "report": str(output_dir / "topk_sweep.json"),
        "summary": str(output_dir / "summary.md"),
        "figure": str(output_dir / "topk_transfer_sweep.pdf"),
        "overlap_figure": str(output_dir / "topk_overlap_sweep.pdf"),
        "rank_spearman": report["rank_spearman_map_vs_qmdp_intent"],
    }, indent=2))


if __name__ == "__main__":
    main()
