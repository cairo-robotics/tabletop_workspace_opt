#!/usr/bin/env python3
"""Validate and analyze the standardized optimized-vs-random MuJoCo study."""

import argparse
import glob
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "task_success": ("Task success", "proportion"),
    "intent_correct": ("Correct intent commit", "proportion"),
    "commit_time_capped_sec": ("Intent commit time (capped)", "seconds"),
    "correct_commit_time_capped_sec": (
        "Correct-intent commit time (failure-capped)", "seconds"),
    "completion_time_sec": ("Observed termination time", "seconds"),
    "successful_completion_time_capped_sec": (
        "Successful completion time (failure-capped)", "seconds"),
    "first_correct_confident_capped_sec": (
        "Time to first correct confident inference (capped)", "seconds"),
    "wrong_confident_time_sec": ("Wrong-confident time", "seconds"),
    "path_length_m": ("End-effector path length", "meters"),
    "joystick_effort_step_m": ("Joystick effort", "step-meters"),
}


def metric_value(row, metric, censor_sec):
    if metric in ("commit_time_capped_sec", "correct_commit_time_capped_sec"):
        if metric == "correct_commit_time_capped_sec" and not row["intent_correct"]:
            return censor_sec
        for sample in row["trajectory"]:
            if sample.get("selected_index") is not None:
                return float(sample["time_sec"])
        return censor_sec
    if metric == "successful_completion_time_capped_sec":
        return float(row["completion_time_sec"]) if row["task_success"] else censor_sec
    if metric == "first_correct_confident_capped_sec":
        value = row["first_correct_confident_sec"]
        return censor_sec if value is None else float(value)
    return float(row[metric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--censor-sec", type=float, default=30.0)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    files = sorted(glob.glob(str(input_dir / "layout_pair_*.json")))
    if len(files) != 10:
        raise RuntimeError("expected 10 layout files, found {}".format(len(files)))

    rows = []
    costs = []
    for path in files:
        payload = json.load(open(path, encoding="utf-8"))
        layout_index = int(payload["random_layout_index"])
        episodes = payload["episodes"]
        costs.append(float(payload.get("estimated_api_cost_usd_this_run", 0.0)))
        for row in episodes:
            item = dict(row)
            item["layout_index"] = layout_index
            rows.append(item)

    expected_algorithms = {"bayesian", "pomdp_learned_q"}
    if {r["algorithm"] for r in rows} != expected_algorithms:
        raise RuntimeError("algorithm set is not standardized")
    keys = [
        (r["layout_index"], r["algorithm"], r["condition"],
         r["target_index"], r["repetition"])
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys detected")
    layouts = sorted({int(r["layout_index"]) for r in rows})
    targets = sorted({int(r["target_index"]) for r in rows})
    repetitions = sorted({int(r["repetition"]) for r in rows})
    conditions = sorted({str(r["condition"]) for r in rows})
    if layouts != list(range(10)) or targets != list(range(7)):
        raise RuntimeError("expected layout indices 0..9 and target indices 0..6")
    if repetitions != list(range(len(repetitions))):
        raise RuntimeError("repetition indices must be consecutive from zero")
    if conditions != ["optimized", "random"]:
        raise RuntimeError("condition set is not standardized")
    expected_per_layout = (
        len(expected_algorithms) * len(conditions) * len(targets)
        * len(repetitions)
    )
    layout_counts = {
        layout_index: sum(r["layout_index"] == layout_index for r in rows)
        for layout_index in layouts
    }
    if any(value != expected_per_layout for value in layout_counts.values()):
        raise RuntimeError(
            "incomplete layout episode counts: {} expected {} each".format(
                layout_counts, expected_per_layout))

    rng = np.random.default_rng(args.seed)
    algorithms = sorted(expected_algorithms)
    statistics = {}
    per_layout = {}
    for algorithm in algorithms:
        algorithm_rows = [r for r in rows if r["algorithm"] == algorithm]
        keyed = {
            (r["layout_index"], r["target_index"], r["repetition"], r["condition"]): r
            for r in algorithm_rows
        }
        pairs = []
        for layout_index in layouts:
            for target_index in targets:
                for repetition in repetitions:
                    opt = keyed[(layout_index, target_index, repetition, "optimized")]
                    rnd = keyed[(layout_index, target_index, repetition, "random")]
                    pairs.append((layout_index, opt, rnd))
        statistics[algorithm] = {}
        per_layout[algorithm] = {}
        for metric, (label, unit) in METRICS.items():
            opt_values = np.asarray([
                metric_value(opt, metric, args.censor_sec) for _, opt, _ in pairs])
            rnd_values = np.asarray([
                metric_value(rnd, metric, args.censor_sec) for _, _, rnd in pairs])
            layout_diffs = np.asarray([
                np.mean([
                    metric_value(opt, metric, args.censor_sec)
                    - metric_value(rnd, metric, args.censor_sec)
                    for lid, opt, rnd in pairs if lid == layout_index
                ])
                for layout_index in layouts
            ])
            sampled = rng.integers(
                0, len(layouts), size=(args.bootstrap_samples, len(layouts)))
            boot = np.mean(layout_diffs[sampled], axis=1)
            statistics[algorithm][metric] = {
                "label": label,
                "unit": unit,
                "optimized_mean": float(np.mean(opt_values)),
                "optimized_sd_across_layouts": float(np.std([
                    np.mean([
                        metric_value(opt, metric, args.censor_sec)
                        for lid, opt, _ in pairs if lid == layout_index
                    ])
                    for layout_index in layouts
                ], ddof=1)) if len(layouts) > 1 else 0.0,
                "random_mean": float(np.mean(rnd_values)),
                "random_sd_across_layouts": float(np.std([
                    np.mean([
                        metric_value(rnd, metric, args.censor_sec)
                        for lid, _, rnd in pairs if lid == layout_index
                    ])
                    for layout_index in layouts
                ], ddof=1)) if len(layouts) > 1 else 0.0,
                "paired_difference_optimized_minus_random": float(
                    np.mean(opt_values - rnd_values)),
                "cluster_bootstrap_ci95_low": float(np.percentile(boot, 2.5)),
                "cluster_bootstrap_ci95_high": float(np.percentile(boot, 97.5)),
                "clusters": len(layouts),
                "paired_episodes": len(pairs),
                "bootstrap_samples": args.bootstrap_samples,
            }
            per_layout[algorithm][metric] = {
                str(index): float(value) for index, value in enumerate(layout_diffs)}

    report = {
        "schema_version": 1,
        "design": "optimized vs 10 held-out random layouts; paired within algorithm",
        "complete": True,
        "episodes": len(rows),
        "layouts": len(layouts),
        "targets": len(targets),
        "repetitions": len(repetitions),
        "algorithms": algorithms,
        "conditions": ["optimized", "random"],
        "paired_episodes_per_algorithm": len(layouts) * len(targets) * len(repetitions),
        "api_cost_usd_final_runs_excluding_cache_prefill": float(sum(costs)),
        "statistics": statistics,
        "per_layout_paired_differences": per_layout,
    }
    report_path = input_dir / "paired_analysis.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)
    chart_metrics = [
        "intent_correct", "correct_commit_time_capped_sec",
        "successful_completion_time_capped_sec",
    ]
    colors = {"random": "#8A94A6", "optimized": "#1976D2"}
    for row_index, algorithm in enumerate(algorithms):
        for col_index, metric in enumerate(chart_metrics):
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            values = [scale * stat["random_mean"], scale * stat["optimized_mean"]]
            errors = [
                scale * stat["random_sd_across_layouts"],
                scale * stat["optimized_sd_across_layouts"],
            ]
            ax = axes[row_index, col_index]
            ax.bar(
                [0, 1], values, yerr=errors,
                color=[colors["random"], colors["optimized"]], width=0.62,
                capsize=5, error_kw={"elinewidth": 1.4, "capthick": 1.4})
            ax.set_xticks([0, 1], ["Random", "Optimized"])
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
        "VLM joystick simulation: optimized vs held-out random layouts\n"
        "bars: mean · error bars: ±1 SD across {} layouts".format(len(layouts)),
        fontweight="bold")
    figure_path = input_dir / "workspace_comparison_summary.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")

    markdown_path = input_dir / "summary.md"
    lines = [
        "# Standardized VLM workspace comparison", "",
        "{} held-out random layouts, {} targets, {} repetitions, paired optimized/random comparison.".format(
            len(layouts), len(targets), len(repetitions)),
        "Completion time includes failures capped at 30 s and the fixed 1.2 s grasp + 0.8 s lift for confirmed trials.",
        "", "| Algorithm | Metric | Random | Optimized | Opt − Random | Cluster bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for algorithm in algorithms:
        for metric in chart_metrics + [
                "task_success", "first_correct_confident_capped_sec",
                "wrong_confident_time_sec", "commit_time_capped_sec",
                "completion_time_sec"]:
            stat = statistics[algorithm][metric]
            scale = 100.0 if stat["unit"] == "proportion" else 1.0
            unit = " pp" if scale == 100.0 else " s"
            lines.append("| {} | {} | {:.2f}{} | {:.2f}{} | {:+.2f}{} | [{:+.2f}, {:+.2f}]{} |".format(
                algorithm, stat["label"], scale * stat["random_mean"],
                "%" if scale == 100.0 else " s",
                scale * stat["optimized_mean"], "%" if scale == 100.0 else " s",
                scale * stat["paired_difference_optimized_minus_random"], unit,
                scale * stat["cluster_bootstrap_ci95_low"],
                scale * stat["cluster_bootstrap_ci95_high"], unit))
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    print(json.dumps({
        "report": str(report_path), "figure": str(figure_path),
        "markdown": str(markdown_path), "episodes": len(rows),
        "api_cost_usd_final_runs_excluding_cache_prefill": sum(costs),
    }, indent=2))


if __name__ == "__main__":
    main()
