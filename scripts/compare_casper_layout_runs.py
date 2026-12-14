#!/usr/bin/env python3
"""Compare two CASPER trial-analysis CSV files with pick-focused metrics."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = [
    ("mean_api_latency_sec", "Mean VLM latency (s, lower is better)"),
    ("correct_before_commit_rate", "Correct confidence before commit (higher is better)"),
    ("first_correct_confident_sec", "First correct confident prediction (s, lower is better)"),
    ("time_to_commit_sec", "Time to commit (s, lower is better)"),
    ("wrong_confident_before_commit", "Wrong confident predictions before commit (lower is better)"),
    ("intent_switches", "Intent switches / pick trial (lower is better)"),
    ("pick_duration_sec", "Pick completion time (s, lower is better)"),
    ("teleop_distance_m", "Teleoperation distance (m, lower is better)"),
]


def read_pick_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("step_role") == "pickup"]


def number(row, key):
    value = row.get(key, "")
    return None if value == "" else float(value)


def boolean(row, key):
    return row.get(key, "").strip().lower() == "true"


def mean(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return sum(values) / len(values) if values else float("nan")


def summarize(rows):
    first_correct = [number(row, "casper_first_confident_target_prediction_sec") for row in rows]
    first_correct = [value for value in first_correct if value is not None]
    return {
        "pick_trials": len(rows),
        "successful_pick_trials": sum(boolean(row, "success") for row in rows),
        "first_correct_observed_trials": len(first_correct),
        "correct_before_commit_rate": mean(
            [float(boolean(row, "casper_first_confident_target_before_commit")) for row in rows]
        ),
        "first_correct_confident_sec": mean(first_correct),
        "time_to_commit_sec": mean([number(row, "time_to_commit_sec") for row in rows]),
        "wrong_confident_before_commit": mean(
            [number(row, "casper_wrong_confident_before_commit_count") for row in rows]
        ),
        "intent_switches": mean([number(row, "casper_intent_switch_count") for row in rows]),
        "pick_duration_sec": mean([number(row, "duration_sec") for row in rows]),
        "teleop_distance_m": mean([number(row, "teleop_distance_m") for row in rows]),
        "mean_api_latency_sec": mean([number(row, "casper_mean_latency_sec") for row in rows]),
    }


def write_summary(path, optimized, baseline):
    fields = ["metric", "optimized", "baseline", "baseline_minus_optimized"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in ["pick_trials", "successful_pick_trials", "first_correct_observed_trials"] + [
            key for key, _ in METRICS
        ]:
            opt = optimized[key]
            base = baseline[key]
            writer.writerow(
                {
                    "metric": key,
                    "optimized": opt,
                    "baseline": base,
                    "baseline_minus_optimized": base - opt,
                }
            )


def plot(path, optimized, baseline):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    colors = ["#3478D4", "#F28E45"]
    for ax, (key, title) in zip(axes.flat, METRICS):
        values = [optimized[key], baseline[key]]
        bars = ax.bar(["Optimized", "Baseline"], values, color=colors, width=0.62)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        upper = max(values) if values else 1.0
        padding = max(upper * 0.04, 0.02)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + padding,
                "{:.2f}".format(value),
                ha="center",
                va="bottom",
                fontsize=10,
            )
        ax.set_ylim(0, max(upper + padding * 4, 0.1))
    fig.suptitle(
        "CASPER Layout Comparison (pick trials only, n={} per condition)".format(
            optimized["pick_trials"]
        ),
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimized", required=True, help="Optimized trial-analysis CSV")
    parser.add_argument("--baseline", required=True, help="Baseline trial-analysis CSV")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    optimized = summarize(read_pick_rows(args.optimized))
    baseline = summarize(read_pick_rows(args.baseline))
    if not optimized["pick_trials"] or not baseline["pick_trials"]:
        raise RuntimeError("both inputs must contain at least one pickup trial")

    csv_path = output_dir / "casper_pick_comparison.csv"
    image_path = output_dir / "casper_pick_comparison.png"
    write_summary(csv_path, optimized, baseline)
    plot(image_path, optimized, baseline)
    print("Wrote {}".format(csv_path))
    print("Wrote {}".format(image_path))


if __name__ == "__main__":
    main()
