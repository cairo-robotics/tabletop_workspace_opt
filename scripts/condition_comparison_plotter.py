#!/usr/bin/env python3
"""Generate condition-comparison CSV and plots from trial/block analysis exports."""

import argparse
import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLOCK_METRICS = [
    (("success_rate_all",), "Success Rate", "success_rate_all"),
    (("mean_duration_sec",), "Task Completion Time (s)", "mean_duration_sec"),
    (("mean_time_to_commit_sec",), "Time To Commit (s)", "mean_time_to_commit_sec"),
    (
        (
            "pomdp_precommit_final_target_match_rate",
            "promptdp_precommit_final_target_match_rate",
            "casper_final_target_match_rate",
        ),
        "Final Intent Match Rate",
        "advisor_final_intent_match_rate",
    ),
    (
        (
            "mean_pomdp_precommit_wrong_confident_rate",
            "mean_promptdp_precommit_wrong_confident_rate",
            "mean_casper_wrong_confident_rate",
        ),
        "False-Confident Rate",
        "advisor_false_confident_rate",
    ),
    (
        (
            "mean_pomdp_precommit_wrong_confident_count",
            "mean_promptdp_precommit_wrong_confident_count",
            "mean_casper_wrong_confident_count",
        ),
        "Wrong Confident Count",
        "advisor_wrong_confident_count",
    ),
    (
        (
            "mean_pomdp_precommit_intent_switch_count",
            "mean_promptdp_precommit_intent_switch_count",
            "mean_casper_intent_switch_count",
        ),
        "Intent Switches / Trial",
        "advisor_intent_switch_count",
    ),
    (
        (
            "mean_pomdp_precommit_first_confident_target_prediction_sec",
            "mean_promptdp_precommit_first_confident_target_prediction_sec",
            "mean_casper_first_confident_target_prediction_sec",
        ),
        "First Confident Correct Intent (s)",
        "advisor_first_confident_target_prediction_sec",
    ),
]

TRIAL_METRICS = [
    (("success",), "Success", "success"),
    (("duration_sec",), "Task Completion Time (s)", "duration_sec"),
    (("time_to_commit_sec",), "Time To Commit (s)", "time_to_commit_sec"),
    (
        (
            "pomdp_precommit_final_matches_target",
            "promptdp_precommit_final_matches_target",
            "casper_final_matches_target",
        ),
        "Final Intent Match",
        "advisor_final_intent_match",
    ),
    (
        (
            "pomdp_precommit_wrong_confident_rate",
            "promptdp_precommit_wrong_confident_rate",
            "casper_wrong_confident_rate",
        ),
        "False-Confident Rate",
        "advisor_false_confident_rate",
    ),
    (
        (
            "pomdp_precommit_wrong_confident_count",
            "promptdp_precommit_wrong_confident_count",
            "casper_wrong_confident_count",
        ),
        "Wrong Confident Count",
        "advisor_wrong_confident_count",
    ),
    (
        (
            "pomdp_precommit_intent_switch_count",
            "promptdp_precommit_intent_switch_count",
            "casper_intent_switch_count",
        ),
        "Intent Switch Count",
        "advisor_intent_switch_count",
    ),
    (
        (
            "pomdp_precommit_first_confident_target_prediction_sec",
            "promptdp_precommit_first_confident_target_prediction_sec",
            "casper_first_confident_target_prediction_sec",
        ),
        "First Confident Correct Intent (s)",
        "advisor_first_confident_target_prediction_sec",
    ),
]


def _read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float_or_none(value):
    if value in (None, ""):
        return None
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return 1.0 if value.strip().lower() == "true" else 0.0
    return float(value)


def _resolve_metric(row, keys):
    for key in keys:
        value = _float_or_none(row.get(key))
        if value is not None:
            return value
    return None


def _safe_diff(a, b):
    if a is None or b is None:
        return ""
    return b - a


def _write_summary_csv(output_path, optimized_row, unoptimized_row):
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["metric", "optimized", "unoptimized", "diff_unoptimized_minus_optimized"],
        )
        writer.writeheader()
        for keys, _label, output_name in BLOCK_METRICS:
            opt = _resolve_metric(optimized_row, keys)
            unopt = _resolve_metric(unoptimized_row, keys)
            writer.writerow(
                {
                    "metric": output_name,
                    "optimized": "" if opt is None else opt,
                    "unoptimized": "" if unopt is None else unopt,
                    "diff_unoptimized_minus_optimized": _safe_diff(opt, unopt),
                }
            )


def _plot_block_metrics(output_path, optimized_row, unoptimized_row):
    n_cols = 4
    n_rows = int(math.ceil(len(BLOCK_METRICS) / float(n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    axes = axes.flatten()
    for ax, (keys, label, _output_name) in zip(axes, BLOCK_METRICS):
        opt_value = _resolve_metric(optimized_row, keys) or 0.0
        unopt_value = _resolve_metric(unoptimized_row, keys) or 0.0
        ax.bar(["optimized", "unoptimized"], [opt_value, unopt_value], color=["#1f77b4", "#d62728"])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[len(BLOCK_METRICS):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_trial_distributions(output_path, optimized_trials, unoptimized_trials):
    n_cols = 4
    n_rows = int(math.ceil(len(TRIAL_METRICS) / float(n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3.5 * n_rows))
    axes = axes.flatten()
    for ax, (keys, label, _output_name) in zip(axes, TRIAL_METRICS):
        opt_values = [_resolve_metric(row, keys) for row in optimized_trials]
        opt_values = [value for value in opt_values if value is not None]
        unopt_values = [_resolve_metric(row, keys) for row in unoptimized_trials]
        unopt_values = [value for value in unopt_values if value is not None]
        ax.boxplot(
            [opt_values, unopt_values],
            labels=["optimized", "unoptimized"],
            patch_artist=True,
            boxprops={"facecolor": "#cfe2f3"},
            medianprops={"color": "#1f1f1f"},
        )
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[len(TRIAL_METRICS):]:
        ax.axis("off")
    fig.suptitle("Condition Comparison: Trial-Level Distributions", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimized-block", required=True, help="Path to optimized block analysis CSV")
    parser.add_argument("--unoptimized-block", required=True, help="Path to unoptimized block analysis CSV")
    parser.add_argument("--optimized-trial", required=True, help="Path to optimized trial analysis CSV")
    parser.add_argument("--unoptimized-trial", required=True, help="Path to unoptimized trial analysis CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for plots and summary CSV")
    args = parser.parse_args()

    output_dir = Path(os.path.expanduser(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    optimized_block_rows = _read_csv_rows(os.path.expanduser(args.optimized_block))
    unoptimized_block_rows = _read_csv_rows(os.path.expanduser(args.unoptimized_block))
    optimized_trial_rows = _read_csv_rows(os.path.expanduser(args.optimized_trial))
    unoptimized_trial_rows = _read_csv_rows(os.path.expanduser(args.unoptimized_trial))
    if not optimized_block_rows or not unoptimized_block_rows:
        raise RuntimeError("block analysis CSV is empty")

    optimized_block = optimized_block_rows[0]
    unoptimized_block = unoptimized_block_rows[0]

    _write_summary_csv(output_dir / "condition_comparison_summary.csv", optimized_block, unoptimized_block)
    _plot_block_metrics(output_dir / "condition_comparison_block_metrics.png", optimized_block, unoptimized_block)
    _plot_trial_distributions(
        output_dir / "condition_comparison_trial_distributions.png",
        optimized_trial_rows,
        unoptimized_trial_rows,
    )

    print("Wrote comparison outputs to {}".format(output_dir))


if __name__ == "__main__":
    main()
