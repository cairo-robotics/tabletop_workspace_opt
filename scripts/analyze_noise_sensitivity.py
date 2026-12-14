#!/usr/bin/env python3
"""Cluster-aware low/medium/high workspace-optimization sensitivity analysis."""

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


PROFILES = ("low", "medium", "high")
ALGORITHMS = ("bayesian", "pomdp_learned_q")
METRICS = {
    "intent_correct": ("Intent accuracy", "proportion", True),
    "task_success": ("Task success", "proportion", True),
    "commit_time_capped_sec": ("Commit time", "seconds", False),
    "correct_commit_time_capped_sec": (
        "Correct-commit time", "seconds", False),
    "completion_time_sec": ("Completion time", "seconds", False),
    "successful_completion_time_capped_sec": (
        "Successful-completion time", "seconds", False),
    "wrong_confident_time_sec": ("Wrong-confident time", "seconds", False),
}


def metric_value(row, metric, censor_sec):
    if metric in ("commit_time_capped_sec", "correct_commit_time_capped_sec"):
        if metric == "correct_commit_time_capped_sec" and not row["intent_correct"]:
            return float(censor_sec)
        for sample in row["trajectory"]:
            if sample.get("selected_index") is not None:
                return float(sample["time_sec"])
        return float(censor_sec)
    if metric == "successful_completion_time_capped_sec":
        return (
            float(row["completion_time_sec"])
            if row["task_success"] else float(censor_sec)
        )
    return float(row[metric])


def load_rows(directory, repetitions):
    paths = sorted(glob.glob(str(Path(directory) / "layout_pair_*.json")))
    if len(paths) != 10:
        raise RuntimeError("{}: expected 10 layout files".format(directory))
    rows = []
    cost = 0.0
    for path in paths:
        payload = json.load(open(path, encoding="utf-8"))
        layout_index = int(payload["random_layout_index"])
        cost += float(payload.get("estimated_api_cost_usd_this_run", 0.0))
        for episode in payload["episodes"]:
            if int(episode["repetition"]) >= repetitions:
                continue
            row = dict(episode)
            row["layout_index"] = layout_index
            rows.append(row)
    expected = 10 * 7 * repetitions * 2 * 2
    if len(rows) != expected:
        raise RuntimeError(
            "{}: found {} balanced episodes, expected {}".format(
                directory, len(rows), expected))
    keys = [
        (r["layout_index"], r["target_index"], r["repetition"],
         r["algorithm"], r["condition"])
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("{}: duplicate episode keys".format(directory))
    return rows, cost


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-dir", required=True)
    parser.add_argument("--medium-dir", required=True)
    parser.add_argument("--high-dir", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20273001)
    parser.add_argument("--censor-sec", type=float, default=30.0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    directories = {
        "low": args.low_dir,
        "medium": args.medium_dir,
        "high": args.high_dir,
    }
    rows_by_profile = {}
    costs = {}
    for profile, directory in directories.items():
        rows_by_profile[profile], costs[profile] = load_rows(
            directory, args.repetitions)

    effects = {}
    summaries = {}
    per_layout = {}
    for profile in PROFILES:
        effects[profile] = {}
        summaries[profile] = {}
        per_layout[profile] = {}
        rows = rows_by_profile[profile]
        for algorithm in ALGORITHMS:
            effects[profile][algorithm] = {}
            summaries[profile][algorithm] = {}
            per_layout[profile][algorithm] = {}
            selected = [r for r in rows if r["algorithm"] == algorithm]
            for metric, (label, unit, higher_is_better) in METRICS.items():
                condition_values = {}
                for condition in ("random", "optimized"):
                    condition_values[condition] = np.asarray([
                        metric_value(r, metric, args.censor_sec)
                        for r in selected if r["condition"] == condition
                    ])
                layout_effects = []
                for layout_index in range(10):
                    optimized = [
                        metric_value(r, metric, args.censor_sec) for r in selected
                        if r["layout_index"] == layout_index
                        and r["condition"] == "optimized"
                    ]
                    random = [
                        metric_value(r, metric, args.censor_sec) for r in selected
                        if r["layout_index"] == layout_index
                        and r["condition"] == "random"
                    ]
                    layout_effects.append(float(np.mean(optimized) - np.mean(random)))
                per_layout[profile][algorithm][metric] = layout_effects
                summaries[profile][algorithm][metric] = {
                    "label": label,
                    "unit": unit,
                    "higher_is_better": higher_is_better,
                    "random_mean": float(np.mean(condition_values["random"])),
                    "optimized_mean": float(np.mean(condition_values["optimized"])),
                }

    rng = np.random.default_rng(args.seed)
    sampled_layouts = rng.integers(
        0, 10, size=(args.bootstrap_samples, 10))
    for profile in PROFILES:
        for algorithm in ALGORITHMS:
            for metric in METRICS:
                values = np.asarray(per_layout[profile][algorithm][metric])
                boot = np.mean(values[sampled_layouts], axis=1)
                effects[profile][algorithm][metric] = {
                    "optimized_minus_random": float(np.mean(values)),
                    "cluster_bootstrap_ci95": interval(boot),
                    "favorable_layouts": int(np.sum(
                        values > 0.0 if METRICS[metric][2] else values < 0.0)),
                    "layout_effects": [float(value) for value in values],
                }

    interactions = {"algorithm_by_layout": {}, "noise_by_layout": {}, "three_way": {}}
    for profile in PROFILES:
        interactions["algorithm_by_layout"][profile] = {}
        for metric in METRICS:
            bayes = np.asarray(per_layout[profile]["bayesian"][metric])
            pomdp = np.asarray(per_layout[profile]["pomdp_learned_q"][metric])
            contrast = pomdp - bayes
            boot = np.mean(contrast[sampled_layouts], axis=1)
            interactions["algorithm_by_layout"][profile][metric] = {
                "pomdp_effect_minus_bayesian_effect": float(np.mean(contrast)),
                "cluster_bootstrap_ci95": interval(boot),
            }
    for algorithm in ALGORITHMS:
        interactions["noise_by_layout"][algorithm] = {}
        for metric in METRICS:
            low = np.asarray(per_layout["low"][algorithm][metric])
            high = np.asarray(per_layout["high"][algorithm][metric])
            contrast = high - low
            boot = np.mean(contrast[sampled_layouts], axis=1)
            interactions["noise_by_layout"][algorithm][metric] = {
                "high_noise_effect_minus_low_noise_effect": float(np.mean(contrast)),
                "cluster_bootstrap_ci95": interval(boot),
            }
    for metric in METRICS:
        bayes_change = (
            np.asarray(per_layout["high"]["bayesian"][metric])
            - np.asarray(per_layout["low"]["bayesian"][metric]))
        pomdp_change = (
            np.asarray(per_layout["high"]["pomdp_learned_q"][metric])
            - np.asarray(per_layout["low"]["pomdp_learned_q"][metric]))
        contrast = pomdp_change - bayes_change
        boot = np.mean(contrast[sampled_layouts], axis=1)
        interactions["three_way"][metric] = {
            "pomdp_minus_bayesian_high_minus_low": float(np.mean(contrast)),
            "cluster_bootstrap_ci95": interval(boot),
        }

    report = {
        "schema_version": 1,
        "design": (
            "paired optimized-vs-random factorial noise sensitivity; "
            "layout-cluster bootstrap"
        ),
        "layouts": 10,
        "targets": 7,
        "repetitions_per_noise": args.repetitions,
        "episodes_per_noise": 10 * 7 * args.repetitions * 2 * 2,
        "profiles": list(PROFILES),
        "algorithms": list(ALGORITHMS),
        "api_cost_usd_by_source_report": costs,
        "summaries": summaries,
        "effects": effects,
        "interactions": interactions,
        "interpretation_note": (
            "CIs resample the 10 layouts and preserve paired algorithms, noise "
            "levels, targets, repetitions, and conditions within each layout."
        ),
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "noise_sensitivity_analysis.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    plot_metrics = (
        "intent_correct", "successful_completion_time_capped_sec",
        "wrong_confident_time_sec")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), constrained_layout=True)
    x = np.arange(3)
    for row_index, algorithm in enumerate(ALGORITHMS):
        for col_index, metric in enumerate(plot_metrics):
            ax = axes[row_index, col_index]
            means, lows, highs = [], [], []
            scale = 100.0 if METRICS[metric][1] == "proportion" else 1.0
            for profile in PROFILES:
                item = effects[profile][algorithm][metric]
                means.append(scale * item["optimized_minus_random"])
                lows.append(scale * item["cluster_bootstrap_ci95"][0])
                highs.append(scale * item["cluster_bootstrap_ci95"][1])
            means = np.asarray(means)
            ax.errorbar(
                x, means,
                yerr=np.vstack((means - np.asarray(lows), np.asarray(highs) - means)),
                marker="o", linewidth=2, capsize=4, color="#1976D2")
            ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.6)
            ax.set_xticks(x, ["Low", "Medium", "High"])
            ax.set_title(METRICS[metric][0] + " effect")
            ax.grid(axis="y", alpha=0.25)
            if col_index == 0:
                ax.set_ylabel(
                    ("Bayesian SA" if algorithm == "bayesian"
                     else "POMDP + learned-Q SA")
                    + ("\nOpt − random (pp)" if scale == 100.0 else "\nOpt − random (s)"))
    fig.suptitle(
        "Workspace optimization benefit across virtual-user noise levels\n"
        "10 reachable random layouts · 7 targets · 3 paired repetitions",
        fontweight="bold")
    figure_path = output_dir / "noise_sensitivity_summary.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")

    lines = [
        "# Noise sensitivity of workspace optimization", "",
        "Effects are optimized minus random; confidence intervals resample layouts.", "",
        "| Noise | Algorithm | Intent accuracy effect | Task success effect | Successful-completion-time effect | Wrong-confident-time effect |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for profile in PROFILES:
        for algorithm in ALGORITHMS:
            cells = []
            for metric in (
                    "intent_correct", "task_success",
                    "successful_completion_time_capped_sec",
                    "wrong_confident_time_sec"):
                item = effects[profile][algorithm][metric]
                scale = 100.0 if METRICS[metric][1] == "proportion" else 1.0
                suffix = " pp" if scale == 100.0 else " s"
                cells.append(
                    "{:+.2f}{} [{:+.2f}, {:+.2f}]".format(
                        scale * item["optimized_minus_random"], suffix,
                        scale * item["cluster_bootstrap_ci95"][0],
                        scale * item["cluster_bootstrap_ci95"][1]))
            lines.append("| {} | {} | {} | {} | {} | {} |".format(
                profile, algorithm, *cells))
    markdown_path = output_dir / "noise_sensitivity_summary.md"
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    print(json.dumps({
        "report": str(report_path),
        "figure": str(figure_path),
        "markdown": str(markdown_path),
        "balanced_episodes": 3 * 10 * 7 * args.repetitions * 2 * 2,
    }, indent=2))


if __name__ == "__main__":
    main()
