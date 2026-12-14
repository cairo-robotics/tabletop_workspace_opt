#!/usr/bin/env python3
"""Analyze a paired held-out-decoder optimized-vs-baseline MuJoCo pilot."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "intent_correct": ("Correct intent commit", "proportion"),
    "task_success": ("Task success", "proportion"),
    "completion_capped": ("Successful completion (failure-capped)", "seconds"),
    "first_correct_capped": ("First correct confident inference (capped)", "seconds"),
    "wrong_confident_time_sec": ("Wrong-confident time", "seconds"),
}


def metric_value(row, metric, cap):
    if metric == "completion_capped":
        return float(row["completion_time_sec"]) if row["task_success"] else float(cap)
    if metric == "first_correct_capped":
        value = row.get("first_correct_confident_sec")
        return float(cap) if value is None else float(value)
    return float(row[metric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline-condition", default="baseline")
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--cap-sec", type=float, default=30.0)
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2026110203)
    args = parser.parse_args()

    payload = json.load(open(args.input, encoding="utf-8"))
    rows = list(payload["episodes"])
    if args.repetitions is not None:
        rows = [row for row in rows if int(row["repetition"]) < args.repetitions]
    algorithms = sorted({row["algorithm"] for row in rows})
    conditions = sorted({row["condition"] for row in rows})
    targets = sorted({int(row["target_index"]) for row in rows})
    repetitions = sorted({int(row["repetition"]) for row in rows})
    if conditions != sorted([args.baseline_condition, "optimized"]):
        raise RuntimeError("unexpected conditions: {}".format(conditions))
    keyed = {
        (row["algorithm"], row["condition"], int(row["target_index"]),
         int(row["repetition"])): row for row in rows
    }
    expected = len(algorithms) * 2 * len(targets) * len(repetitions)
    if len(rows) != expected or len(keyed) != expected:
        raise RuntimeError(
            "incomplete or duplicate pilot: {} rows, expected {}".format(
                len(rows), expected))

    rng = np.random.default_rng(args.seed)
    statistics = {}
    for algorithm in algorithms:
        statistics[algorithm] = {}
        for metric, (label, unit) in METRICS.items():
            baseline = []
            optimized = []
            paired_by_target = []
            for target in targets:
                target_diffs = []
                for repetition in repetitions:
                    base_row = keyed[(algorithm, args.baseline_condition, target, repetition)]
                    opt_row = keyed[(algorithm, "optimized", target, repetition)]
                    base_value = metric_value(base_row, metric, args.cap_sec)
                    opt_value = metric_value(opt_row, metric, args.cap_sec)
                    baseline.append(base_value)
                    optimized.append(opt_value)
                    target_diffs.append(opt_value - base_value)
                paired_by_target.append(target_diffs)
            paired = np.asarray(paired_by_target, dtype=float)
            sampled = rng.integers(
                0, len(repetitions),
                size=(args.bootstrap_samples, len(targets), len(repetitions)))
            target_axis = np.arange(len(targets))[None, :, None]
            boot = np.mean(paired[target_axis, sampled], axis=(1, 2))
            statistics[algorithm][metric] = {
                "label": label, "unit": unit,
                "baseline_mean": float(np.mean(baseline)),
                "baseline_sd_across_repetitions": float(np.std([
                    np.mean([
                        metric_value(
                            keyed[(algorithm, args.baseline_condition, target, repetition)],
                            metric, args.cap_sec)
                        for target in targets])
                    for repetition in repetitions], ddof=1)) if len(repetitions) > 1 else 0.0,
                "optimized_mean": float(np.mean(optimized)),
                "optimized_sd_across_repetitions": float(np.std([
                    np.mean([
                        metric_value(
                            keyed[(algorithm, "optimized", target, repetition)],
                            metric, args.cap_sec)
                        for target in targets])
                    for repetition in repetitions], ddof=1)) if len(repetitions) > 1 else 0.0,
                "optimized_minus_baseline": float(np.mean(paired)),
                "target_effects_optimized_minus_baseline": {
                    str(target): float(np.mean(paired[index]))
                    for index, target in enumerate(targets)},
                "paired_noise_bootstrap_ci95": [
                    float(np.percentile(boot, 2.5)),
                    float(np.percentile(boot, 97.5))],
            }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "design": "held-out decoder; paired optimized versus naive baseline",
        "episodes": len(rows), "targets": len(targets),
        "repetitions": len(repetitions), "algorithms": algorithms,
        "failure_cap_sec": args.cap_sec,
        "api_usage_source": payload.get("api_usage_this_run", {}),
        "api_cost_usd_source": payload.get("estimated_api_cost_usd_this_run", 0.0),
        "statistics": statistics,
    }
    report_path = output_dir / "paired_transfer_analysis.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    chart_metrics = (
        "intent_correct", "first_correct_capped",
        "wrong_confident_time_sec", "completion_capped")
    fig, axes = plt.subplots(len(algorithms), 4, figsize=(15.8, 3.8 * len(algorithms)),
                             squeeze=False, constrained_layout=True)
    for row_index, algorithm in enumerate(algorithms):
        for col_index, metric in enumerate(chart_metrics):
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            values = [scale * stat["baseline_mean"], scale * stat["optimized_mean"]]
            errors = [
                scale * stat["baseline_sd_across_repetitions"],
                scale * stat["optimized_sd_across_repetitions"],
            ]
            axis = axes[row_index, col_index]
            axis.bar(
                [0, 1], values, yerr=errors,
                color=["#8a94a6", "#1976d2"], width=0.62, capsize=5,
                error_kw={"elinewidth": 1.4, "capthick": 1.4})
            axis.set_xticks([0, 1], ["Naive", "Optimized"])
            suffix = "%" if scale == 100.0 else " s"
            for index, value in enumerate(values):
                axis.text(index, value + errors[index], "{:.1f}{}".format(value, suffix),
                          ha="center", va="bottom")
            axis.set_title(stat["label"])
            axis.grid(axis="y", alpha=0.25)
            if scale == 100.0:
                axis.set_ylim(0, max(105, max(
                    value + error for value, error in zip(values, errors)) + 8))
            if col_index == 0:
                axis.set_ylabel(algorithm.replace("_", " ").title())
    fig.suptitle(
        "Held-out decoder transfer: optimized vs naive baseline\n"
        "bars: mean · error bars: ±1 SD across {} paired repetitions".format(
            len(repetitions)),
        fontweight="bold")
    figure_path = output_dir / "transfer_pilot_summary.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Held-out decoder transfer pilot", "",
        "{} paired episodes; {} targets; {} repetitions.".format(
            len(rows), len(targets), len(repetitions)), "",
        "| Decoder | Outcome | Naive | Optimized | Opt - naive | Paired-noise 95% CI |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for algorithm in algorithms:
        for metric in METRICS:
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            shown = "%" if scale == 100.0 else " s"
            effect_unit = " pp" if scale == 100.0 else " s"
            low, high = stat["paired_noise_bootstrap_ci95"]
            lines.append(
                "| {} | {} | {:.2f}{} | {:.2f}{} | {:+.2f}{} | [{:+.2f}, {:+.2f}]{} |".format(
                    algorithm, stat["label"], scale * stat["baseline_mean"], shown,
                    scale * stat["optimized_mean"], shown,
                    scale * stat["optimized_minus_baseline"], effect_unit,
                    scale * low, scale * high, effect_unit))
    summary_path = output_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path), "figure": str(figure_path),
        "summary": str(summary_path), "episodes": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
