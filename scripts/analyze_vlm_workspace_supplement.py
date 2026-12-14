#!/usr/bin/env python3
"""Analyze the image-only VLM workspace supplemental experiment."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = ("naive_two_rows", "current_optimized", "general_observability")
ALGORITHMS = ("bayesian", "pomdp_learned_q")
LABELS = {
    "naive_two_rows": "Naive two-row",
    "current_optimized": "Current optimized",
    "general_observability": "General observability",
    "bayesian": "Bayesian",
    "pomdp_learned_q": "POMDP + learned Q",
}
METRICS = (
    "intent_correct", "task_success", "failure_capped_completion_sec",
    "first_correct_confident_sec_capped", "wrong_confident_time_sec",
    "joystick_effort_step_m", "path_length_m",
)


def enrich(row, cap):
    row = dict(row)
    row["intent_correct"] = float(bool(row["intent_correct"]))
    row["task_success"] = float(bool(row["task_success"]))
    row["failure_capped_completion_sec"] = (
        float(row["completion_time_sec"]) if row["task_success"] else float(cap))
    row["first_correct_confident_sec_capped"] = (
        float(row["first_correct_confident_sec"])
        if row["first_correct_confident_sec"] is not None else float(cap))
    return row


def interval(values, rng, samples):
    values = np.asarray(values, dtype=float)
    estimates = np.asarray([
        np.mean(rng.choice(values, size=len(values), replace=True))
        for _ in range(samples)
    ])
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
        "n": int(len(values)),
    }


def aggregate(rows, rng, samples):
    result = {metric: interval([row[metric] for row in rows], rng, samples)
              for metric in METRICS}
    result["episodes"] = len(rows)
    result["failure_modes"] = dict(Counter(
        "success" if row["task_success"] else (row.get("failure") or "unspecified")
        for row in rows))
    result["intent_correct_task_failed"] = sum(
        row["intent_correct"] and not row["task_success"] for row in rows)
    return result


def paired_delta(rows, algorithm, condition, metric, rng, samples):
    def index(name):
        return {
            (row["target_index"], row["repetition"]): row
            for row in rows if row["algorithm"] == algorithm and row["condition"] == name
        }
    baseline, selected = index("naive_two_rows"), index(condition)
    keys = sorted(set(baseline) & set(selected))
    deltas = [selected[key][metric] - baseline[key][metric] for key in keys]
    return interval(deltas, rng, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--failure-cap-sec", type=float, default=30.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026110309)
    args = parser.parse_args()

    payload = json.load(open(args.input, encoding="utf-8"))
    rows = [enrich(row, args.failure_cap_sec) for row in payload["episodes"]]
    rng = np.random.default_rng(args.seed)
    summary = {
        algorithm: {
            condition: aggregate([
                row for row in rows if row["algorithm"] == algorithm
                and row["condition"] == condition], rng, args.bootstrap_samples)
            for condition in CONDITIONS
        } for algorithm in ALGORITHMS
    }
    paired = {
        algorithm: {
            condition: {
                metric: paired_delta(rows, algorithm, condition, metric, rng,
                                     args.bootstrap_samples)
                for metric in METRICS
            } for condition in CONDITIONS[1:]
        } for algorithm in ALGORITHMS
    }
    per_target = {
        algorithm: {
            condition: {
                str(target): aggregate([
                    row for row in rows if row["algorithm"] == algorithm
                    and row["condition"] == condition and row["target_index"] == target
                ], rng, max(1000, args.bootstrap_samples // 2))
                for target in range(7)
            } for condition in CONDITIONS
        } for algorithm in ALGORITHMS
    }
    report = {
        "schema_version": 1,
        "hypothesis": payload["hypothesis"],
        "design": payload["design"],
        "visual_input_contract": payload["visual_input_contract"],
        "failure_cap_sec": args.failure_cap_sec,
        "episodes": len(rows),
        "episodes_per_cell": 35,
        "summary": summary,
        "paired_delta_vs_naive": paired,
        "delta_sign_note": "condition minus naive; negative is better for time/cost metrics",
        "per_target": per_target,
        "api_usage_final_run": payload.get("api_usage_cumulative"),
        "cache_entries": payload.get("decision_cache_entries"),
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    colors = {
        "naive_two_rows": "#8b96a3", "current_optimized": "#1976a3",
        "general_observability": "#d47a32",
    }
    x = np.arange(len(ALGORITHMS))
    width = 0.24
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    for axis, metric, title, scale in (
        (axes[0, 0], "intent_correct", "Intent commit accuracy", 100.0),
        (axes[0, 1], "task_success", "Task success", 100.0),
        (axes[1, 0], "failure_capped_completion_sec", "Failure-capped completion time", 1.0),
    ):
        for condition_index, condition in enumerate(CONDITIONS):
            means = [summary[a][condition][metric]["mean"] * scale for a in ALGORITHMS]
            lows = [summary[a][condition][metric]["ci95_low"] * scale for a in ALGORITHMS]
            highs = [summary[a][condition][metric]["ci95_high"] * scale for a in ALGORITHMS]
            errors = np.asarray([np.asarray(means) - lows, np.asarray(highs) - means])
            axis.bar(x + (condition_index - 1) * width, means, width,
                     yerr=errors, capsize=3, color=colors[condition],
                     label=LABELS[condition])
        axis.set_xticks(x, [LABELS[value] for value in ALGORITHMS])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylabel("Percent" if scale == 100.0 else "Seconds (30 s failure cap)")
    axes[0, 0].legend(frameon=False, fontsize=9)

    axis = axes[1, 1]
    target_x = np.arange(7)
    offsets = (-0.18, 0.18)
    for algorithm, offset, marker in zip(ALGORITHMS, offsets, ("o", "s")):
        deltas = []
        for target in range(7):
            current = per_target[algorithm]["current_optimized"][str(target)]["intent_correct"]["mean"]
            naive = per_target[algorithm]["naive_two_rows"][str(target)]["intent_correct"]["mean"]
            deltas.append(100.0 * (current - naive))
        axis.plot(target_x + offset, deltas, marker=marker, linewidth=1.5,
                  label=LABELS[algorithm])
    axis.axhline(0.0, color="black", linewidth=1)
    axis.set_xticks(target_x, [str(value) for value in range(30, 37)])
    axis.set_xlabel("Target ID")
    axis.set_ylabel("Current optimized − naive (percentage points)")
    axis.set_title("Per-target intent-accuracy effect")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=9)
    fig.suptitle("Image-only VLM joystick verification (mean and 95% bootstrap CI)",
                 fontweight="bold")
    fig.savefig(output_dir / "vlm_workspace_supplement_summary.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Supplemental experiment S3 — Image-only VLM joystick verification", "",
        "## Hypothesis", "", payload["hypothesis"], "", "## Method", "",
        "- 3 layouts × 2 SA controllers × 7 targets × 5 repetitions = 210 episodes.",
        "- The VLM received only a labeled operator-view PNG, target name, and phase.",
        "- No target/gripper coordinates, relative displacement, distance, or simulator arrays entered the prompt.",
        "- Wrong commits terminated immediately; unsuccessful episodes received a 30 s failure cap.",
        "- Fine adjustment had a pre-registered 5 s window; grasp was automatic after aligned X confirmation.",
        "", "## Result", "",
        "![VLM workspace summary](vlm_workspace_supplement_summary.png)", "",
        "| SA controller | Layout | Intent accuracy | Task success | Failure-capped time |",
        "|---|---|---:|---:|---:|",
    ]
    for algorithm in ALGORITHMS:
        for condition in CONDITIONS:
            cell = summary[algorithm][condition]
            intent = cell["intent_correct"]
            success = cell["task_success"]
            timing = cell["failure_capped_completion_sec"]
            lines.append("| {} | {} | {:.1f}% [{:.1f}, {:.1f}] | {:.1f}% [{:.1f}, {:.1f}] | {:.2f} s [{:.2f}, {:.2f}] |".format(
                LABELS[algorithm], LABELS[condition],
                100 * intent["mean"], 100 * intent["ci95_low"], 100 * intent["ci95_high"],
                100 * success["mean"], 100 * success["ci95_low"], 100 * success["ci95_high"],
                timing["mean"], timing["ci95_low"], timing["ci95_high"]))
    lines.extend(["", "## Paired effect of current optimized versus naive", "",
                  "| SA controller | Intent Δ | Task-success Δ | Failure-capped-time Δ |",
                  "|---|---:|---:|---:|"])
    for algorithm in ALGORITHMS:
        cell = paired[algorithm]["current_optimized"]
        intent, success, timing = (cell["intent_correct"], cell["task_success"],
                                   cell["failure_capped_completion_sec"])
        lines.append("| {} | {:+.1f} pp [{:+.1f}, {:+.1f}] | {:+.1f} pp [{:+.1f}, {:+.1f}] | {:+.2f} s [{:+.2f}, {:+.2f}] |".format(
            LABELS[algorithm], 100 * intent["mean"], 100 * intent["ci95_low"],
            100 * intent["ci95_high"], 100 * success["mean"],
            100 * success["ci95_low"], 100 * success["ci95_high"],
            timing["mean"], timing["ci95_low"], timing["ci95_high"]))
    lines.extend(["", "## Quick conclusion", "",
                  "The image-only VLM experiment provides a held-out virtual-user check of layout effects; interpretation must account for strong target heterogeneity and the small five-repetition per-target sample.", ""])
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "analysis": str(output_dir / "analysis.json"),
        "summary": str(output_dir / "summary.md"),
        "figure": str(output_dir / "vlm_workspace_supplement_summary.png"),
        "episodes": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
