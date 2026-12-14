#!/usr/bin/env python3
"""Robust top-k cross-optimization analysis from disjoint simulation repeats."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICIES = ("bayesian", "pomdp")
METRICS = ("intent_correct", "first_correct_confident_sec_capped",
           "wrong_confident_fraction", "failure_capped_completion_sec")


def truth(value):
    return 1.0 if str(value).lower() == "true" else 0.0


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end
    return ranks


def spearman(first, second):
    return float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])


def aggregate(rows, rng, bootstrap_samples):
    result = {"episodes": len(rows)}
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        estimates = np.asarray([
            np.mean(rng.choice(values, size=len(values), replace=True))
            for _ in range(bootstrap_samples)
        ])
        result[metric] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "ci95_low": float(np.percentile(estimates, 2.5)),
            "ci95_high": float(np.percentile(estimates, 97.5)),
        }
    return result


def score(rows):
    return (
        float(np.mean([row["intent_correct"] for row in rows])),
        -float(np.mean([row["first_correct_confident_sec_capped"] for row in rows])),
        -float(np.mean([row["wrong_confident_fraction"] for row in rows])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--observability-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--selection-repetitions", default="0,1,2,3")
    parser.add_argument("--evaluation-repetitions", default="4,5,6,7")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026110391)
    args = parser.parse_args()

    selection_reps = {int(value) for value in args.selection_repetitions.split(",")}
    evaluation_reps = {int(value) for value in args.evaluation_repetitions.split(",")}
    if selection_reps & evaluation_reps:
        raise ValueError("selection and evaluation repetitions must be disjoint")
    rows = list(csv.DictReader(open(args.episodes, encoding="utf-8")))
    for row in rows:
        row["repetition"] = int(row["repetition"])
        row["intent_correct"] = truth(row["intent_correct"])
        for metric in METRICS[1:]:
            row[metric] = float(row[metric])
    layout_ids = sorted({row["layout_id"] for row in rows})

    selection_scores = {policy: {} for policy in POLICIES}
    top_layouts = {}
    for policy in POLICIES:
        for layout_id in layout_ids:
            selected = [row for row in rows if row["policy"] == policy
                        and row["layout_id"] == layout_id
                        and row["repetition"] in selection_reps]
            selection_scores[policy][layout_id] = score(selected)
        top_layouts[policy] = sorted(
            layout_ids, key=lambda layout_id: selection_scores[policy][layout_id],
            reverse=True)[:args.top_k]

    observability = json.load(open(args.observability_json, encoding="utf-8"))
    geometry = {
        row["layout_id"]: float(row["mean_target_min_angle_deg"])
        for row in observability["layouts"] if row["layout_id"] in layout_ids
    }
    top_layouts["general_observability"] = sorted(
        layout_ids, key=lambda layout_id: geometry[layout_id], reverse=True)[:args.top_k]

    rng = np.random.default_rng(args.seed)
    matrix = {}
    for optimization_target, selected_ids in top_layouts.items():
        matrix[optimization_target] = {}
        for evaluation_policy in POLICIES:
            selected = [row for row in rows if row["policy"] == evaluation_policy
                        and row["layout_id"] in selected_ids
                        and row["repetition"] in evaluation_reps]
            matrix[optimization_target][evaluation_policy] = aggregate(
                selected, rng, args.bootstrap_samples)

    bayes_values = [selection_scores["bayesian"][layout_id][0] for layout_id in layout_ids]
    pomdp_values = [selection_scores["pomdp"][layout_id][0] for layout_id in layout_ids]
    overlap = {}
    for first_index, first in enumerate(top_layouts):
        for second in list(top_layouts)[first_index + 1:]:
            overlap[first + "__" + second] = len(
                set(top_layouts[first]) & set(top_layouts[second]))

    report = {
        "schema_version": 1,
        "analysis": "top-k strategy transfer using disjoint selection/evaluation repetitions",
        "top_k": args.top_k,
        "selection_repetitions": sorted(selection_reps),
        "evaluation_repetitions": sorted(evaluation_reps),
        "selection_rule": [
            "maximize intent correctness",
            "then minimize first-correct-confidence time (failure capped)",
            "then minimize wrong-confident fraction",
        ],
        "top_layouts": top_layouts,
        "top_k_overlap_count": overlap,
        "bayesian_vs_pomdp_layout_intent_rank_spearman": spearman(
            bayes_values, pomdp_values),
        "matrix": matrix,
        "ci_note": "95% nonparametric episode-bootstrap intervals",
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "topk_cross_optimization.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    row_names = ("general_observability", "bayesian", "pomdp")
    row_labels = ("General observability", "Bayesian optimized", "POMDP optimized")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5), constrained_layout=True)
    for axis, metric, title, scale, fmt in (
        (axes[0], "intent_correct", "Held-out intent correctness (%)", 100.0, ".1f"),
        (axes[1], "first_correct_confident_sec_capped",
         "First correct confidence (s; capped)", 1.0, ".2f"),
    ):
        values = np.asarray([
            [matrix[row][policy][metric]["mean"] * scale for policy in POLICIES]
            for row in row_names
        ])
        image = axis.imshow(values, cmap="Blues_r" if metric != "intent_correct" else "Blues",
                            aspect="auto")
        for row_index in range(len(row_names)):
            for col_index in range(len(POLICIES)):
                axis.text(col_index, row_index, format(values[row_index, col_index], fmt),
                          ha="center", va="center", fontweight="bold")
        axis.set_xticks(range(len(POLICIES)), ["Bayesian eval", "POMDP eval"])
        axis.set_yticks(range(len(row_names)), row_labels)
        axis.set_title(title)
        fig.colorbar(image, ax=axis, shrink=0.75)
    fig.suptitle("Cross-optimization transfer: top-10 layouts\nSelection and evaluation use disjoint noise repetitions",
                 fontweight="bold")
    fig.savefig(output_dir / "topk_cross_optimization.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({
        "report": str(output_dir / "topk_cross_optimization.json"),
        "figure": str(output_dir / "topk_cross_optimization.png"),
    }, indent=2))


if __name__ == "__main__":
    main()
