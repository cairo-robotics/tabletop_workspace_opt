#!/usr/bin/env python3
"""Analyze a paired optimized-vs-fixed-baseline MuJoCo experiment."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


METRICS = {
    "intent_correct": ("Correct intent commit", "proportion"),
    "task_success": ("Task success", "proportion"),
    "correct_commit_time_capped_sec": (
        "Correct-intent commit time (failure-capped)", "seconds"),
    "successful_completion_time_capped_sec": (
        "Successful completion time (failure-capped)", "seconds"),
    "wrong_confident_time_sec": ("Wrong-confident time", "seconds"),
}


def metric_value(row, metric, cap_sec):
    if metric == "correct_commit_time_capped_sec":
        if not row["intent_correct"]:
            return float(cap_sec)
        for sample in row["trajectory"]:
            if sample.get("selected_index") is not None:
                return float(sample["time_sec"])
        return float(cap_sec)
    if metric == "successful_completion_time_capped_sec":
        return float(row["completion_time_sec"]) if row["task_success"] else float(cap_sec)
    return float(row[metric])


def plot_layout_comparison(baseline_path, optimized_path, output_path):
    baseline_payload = json.load(open(baseline_path, encoding="utf-8"))
    optimized_payload = json.load(open(optimized_path, encoding="utf-8"))
    layouts = [
        ("Naive baseline", baseline_payload["initial_positions"]),
        ("Optimized", optimized_payload["optimized_positions"]),
    ]
    colors = {
        "bread_bottom": "#4C9BD3", "beef_patty": "#F4A259",
        "tomato": "#5CB85C", "onion": "#EF6F6C", "cheese": "#B497D6",
        "bread_top": "#B48E7C", "lettuce": "#E78AC3",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (title, positions) in zip(axes, layouts):
        for item in positions.values():
            name = item["object_name"]
            x, y = item["xy"]
            if name == "cheese":
                patch = Rectangle((x - 0.035, y - 0.035), 0.07, 0.07,
                                  facecolor=colors[name], edgecolor="#4d4d4d", lw=1.2)
            else:
                patch = Circle((x, y), 0.035, facecolor=colors[name],
                               edgecolor="#4d4d4d", lw=1.2)
            ax.add_patch(patch)
            ax.text(x, y, name, ha="center", va="center", fontsize=8)
        ax.plot(0.40, -0.30, marker="*", markersize=13, color="black", label="task start / plate")
        ax.plot(0.45, 0.16, marker="^", markersize=9, color="#777777", label="scan / home")
        ax.add_patch(Rectangle((0.25, -0.32), 0.60, 0.72, fill=False,
                               linestyle="--", linewidth=1.2, edgecolor="#666666"))
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("x (m)")
        ax.set_xlim(0.22, 0.88)
        ax.set_ylim(-0.35, 0.43)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("y (m)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Formal experimental contrast: naive two-row baseline vs optimized layout",
                 fontweight="bold")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline-condition", default="baseline")
    parser.add_argument("--cap-sec", type=float, default=30.0)
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--repetitions", type=int, default=None,
                        help="Use only repetitions 0..N-1 (useful after a checkpointed run)")
    args = parser.parse_args()

    payload = json.load(open(args.input, encoding="utf-8"))
    rows = payload["episodes"]
    if args.repetitions is not None:
        rows = [row for row in rows if int(row["repetition"]) < args.repetitions]
    algorithms = sorted({row["algorithm"] for row in rows})
    targets = sorted({int(row["target_index"]) for row in rows})
    repetitions = sorted({int(row["repetition"]) for row in rows})
    conditions = sorted({row["condition"] for row in rows})
    expected_conditions = sorted(["optimized", args.baseline_condition])
    if algorithms != ["bayesian", "pomdp_learned_q"]:
        raise RuntimeError("unexpected algorithms: {}".format(algorithms))
    if targets != list(range(7)) or repetitions != list(range(len(repetitions))):
        raise RuntimeError("incomplete target or repetition indices")
    if conditions != expected_conditions:
        raise RuntimeError("unexpected conditions: {}".format(conditions))
    expected = len(algorithms) * len(targets) * len(repetitions) * 2
    if len(rows) != expected:
        raise RuntimeError("found {} episodes; expected {}".format(len(rows), expected))

    keyed = {
        (row["algorithm"], int(row["target_index"]), int(row["repetition"]), row["condition"]): row
        for row in rows
    }
    if len(keyed) != len(rows):
        raise RuntimeError("duplicate episode keys")

    rng = np.random.default_rng(args.seed)
    statistics = {}
    for algorithm in algorithms:
        statistics[algorithm] = {}
        for metric, (label, unit) in METRICS.items():
            baseline = []
            optimized = []
            target_effects = []
            paired_effects = []
            for target in targets:
                target_baseline = []
                target_optimized = []
                for repetition in repetitions:
                    b = keyed[(algorithm, target, repetition, args.baseline_condition)]
                    o = keyed[(algorithm, target, repetition, "optimized")]
                    target_baseline.append(metric_value(b, metric, args.cap_sec))
                    target_optimized.append(metric_value(o, metric, args.cap_sec))
                baseline.extend(target_baseline)
                optimized.extend(target_optimized)
                differences = np.asarray(target_optimized) - np.asarray(target_baseline)
                paired_effects.append(differences)
                target_effects.append(float(np.mean(differences)))
            effects = np.asarray(paired_effects)
            sampled_repetitions = rng.integers(
                0, len(repetitions),
                size=(args.bootstrap_samples, len(targets), len(repetitions)))
            target_axis = np.arange(len(targets))[None, :, None]
            boot = np.mean(effects[target_axis, sampled_repetitions], axis=(1, 2))
            statistics[algorithm][metric] = {
                "label": label,
                "unit": unit,
                "baseline_mean": float(np.mean(baseline)),
                "baseline_sd_across_repetitions": float(np.std([
                    np.mean([
                        metric_value(
                            keyed[(algorithm, target, repetition,
                                   args.baseline_condition)],
                            metric, args.cap_sec)
                        for target in targets
                    ])
                    for repetition in repetitions
                ], ddof=1)) if len(repetitions) > 1 else 0.0,
                "optimized_mean": float(np.mean(optimized)),
                "optimized_sd_across_repetitions": float(np.std([
                    np.mean([
                        metric_value(
                            keyed[(algorithm, target, repetition, "optimized")],
                            metric, args.cap_sec)
                        for target in targets
                    ])
                    for repetition in repetitions
                ], ddof=1)) if len(repetitions) > 1 else 0.0,
                "optimized_minus_baseline": float(np.mean(effects)),
                "stratified_paired_bootstrap_ci95": [
                    float(np.percentile(boot, 2.5)),
                    float(np.percentile(boot, 97.5)),
                ],
                "target_effects": target_effects,
            }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "design": "paired optimized versus fixed naive two-row baseline",
        "input": str(Path(args.input).resolve()),
        "baseline_layout": payload.get("comparison_layout", payload.get("random_layout")),
        "optimized_layout": "results/sandwich_layout_local_angle_repair_seed6231.json",
        "episodes": len(rows),
        "targets": len(targets),
        "repetitions": len(repetitions),
        "algorithms": algorithms,
        "failure_cap_sec": args.cap_sec,
        "api_cost_usd": float(payload.get("estimated_api_cost_usd_this_run", 0.0)),
        "statistics": statistics,
    }
    with open(output_dir / "paired_baseline_analysis.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    chart_metrics = [
        "intent_correct", "task_success", "successful_completion_time_capped_sec"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)
    for row_index, algorithm in enumerate(algorithms):
        for col_index, metric in enumerate(chart_metrics):
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            values = [scale * stat["baseline_mean"], scale * stat["optimized_mean"]]
            errors = [
                scale * stat["baseline_sd_across_repetitions"],
                scale * stat["optimized_sd_across_repetitions"],
            ]
            ax = axes[row_index, col_index]
            ax.bar(
                [0, 1], values, yerr=errors,
                color=["#8A94A6", "#1976D2"], width=0.62,
                capsize=5, error_kw={"elinewidth": 1.4, "capthick": 1.4})
            ax.set_xticks([0, 1], ["Naive baseline", "Optimized"])
            suffix = "%" if scale == 100.0 else " s"
            for index, value in enumerate(values):
                ax.text(index, value + errors[index], "{:.1f}{}".format(value, suffix),
                        ha="center", va="bottom", fontsize=9)
            ax.set_title(stat["label"])
            ax.grid(axis="y", alpha=0.25)
            if scale == 100.0:
                ax.set_ylim(0, max(105, max(
                    value + error for value, error in zip(values, errors)) + 8))
            if col_index == 0:
                ax.set_ylabel("Bayesian SA" if algorithm == "bayesian"
                              else "POMDP + learned-Q SA")
    fig.suptitle(
        "VLM joystick simulation: optimized vs naive two-row baseline\n"
        "bars: mean · error bars: ±1 SD across {} paired repetitions".format(len(repetitions)),
        fontweight="bold")
    fig.savefig(output_dir / "baseline_comparison_summary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    optimized_layout_path = Path(__file__).resolve().parents[1] / "results/sandwich_layout_local_angle_repair_seed6231.json"
    plot_layout_comparison(
        Path(payload.get("comparison_layout", payload.get("random_layout"))),
        optimized_layout_path,
        output_dir / "baseline_vs_optimized_layout.png")

    lines = [
        "# Optimized versus naive two-row baseline", "",
        "{} episodes, 7 targets, {} paired repetitions. Failures are capped at {:.0f} s.".format(
            len(rows), len(repetitions), args.cap_sec), "",
        "| Algorithm | Metric | Baseline | Optimized | Opt − baseline | Paired-noise bootstrap 95% CI |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for algorithm in algorithms:
        for metric in chart_metrics + ["correct_commit_time_capped_sec", "wrong_confident_time_sec"]:
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            shown = "%" if scale == 100.0 else " s"
            effect_unit = " pp" if scale == 100.0 else " s"
            low, high = stat["stratified_paired_bootstrap_ci95"]
            lines.append("| {} | {} | {:.2f}{} | {:.2f}{} | {:+.2f}{} | [{:+.2f}, {:+.2f}]{} |".format(
                algorithm, stat["label"], scale * stat["baseline_mean"], shown,
                scale * stat["optimized_mean"], shown,
                scale * stat["optimized_minus_baseline"], effect_unit,
                scale * low, scale * high, effect_unit))
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(output_dir / "paired_baseline_analysis.json"),
        "figure": str(output_dir / "baseline_comparison_summary.png"),
        "episodes": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
