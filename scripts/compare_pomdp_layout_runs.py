#!/usr/bin/env python3
"""Compare labeled POMDP layout runs exported by trail_analysis_exporter.py."""

import argparse
import csv
import statistics
from pathlib import Path


METRICS = {
    "final_match_rate": ("Final Intent Match Rate", "higher"),
    "prediction_coverage": ("Confident Prediction Coverage", "higher"),
    "wrong_confident_rate": ("False-Confident Prediction Rate", "lower"),
    "intent_switch_count": ("Intent Switches / Trial", "lower"),
    "first_correct_sec": ("First Correct Confident Prediction (s)", "lower"),
    "commit_sec": ("Time To Commit (s)", "lower"),
    "duration_sec": ("Task Completion Time (s)", "lower"),
}


def _float(row, key):
    value = row.get(key, "")
    return float(value) if value not in (None, "") else None


def _mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def _summarize(rows):
    confident = sum(_float(row, "pomdp_precommit_confident_count") or 0 for row in rows)
    wrong = sum(_float(row, "pomdp_precommit_wrong_confident_count") or 0 for row in rows)
    predicted = [row for row in rows if row.get("pomdp_precommit_final_candidate_id")]
    return {
        "trial_count": len(rows),
        "final_match_rate": _mean(
            [row.get("pomdp_precommit_final_matches_target") == "true" for row in rows]
        ),
        "prediction_coverage": len(predicted) / len(rows) if rows else None,
        "wrong_confident_count": int(wrong),
        "wrong_confident_rate": wrong / confident if confident else 0.0,
        "intent_switch_count": _mean(
            [_float(row, "pomdp_precommit_intent_switch_count") for row in rows]
        ),
        "first_correct_sec": _mean(
            [
                _float(row, "pomdp_precommit_first_confident_target_prediction_sec")
                for row in rows
            ]
        ),
        "commit_sec": _mean([_float(row, "time_to_commit_sec") for row in rows]),
        "duration_sec": _mean([_float(row, "duration_sec") for row in rows]),
    }


def _load(paths, condition):
    runs = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        runs.append({"condition": condition, "run": Path(path).stem, "rows": rows})
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--optimized", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", default="pomdp_layout_comparison")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = _load(args.baseline, "baseline") + _load(args.optimized, "optimized")

    run_rows = []
    for run in runs:
        for scope, selected in (
            ("all", run["rows"]),
            ("pick", [row for row in run["rows"] if row.get("step_role") == "pickup"]),
            ("place", [row for row in run["rows"] if row.get("step_role") == "destination"]),
        ):
            run_rows.append(
                {"condition": run["condition"], "run": run["run"], "scope": scope, **_summarize(selected)}
            )

    summary_rows = []
    for condition in ("baseline", "optimized"):
        condition_runs = [run for run in runs if run["condition"] == condition]
        all_rows = [row for run in condition_runs for row in run["rows"]]
        for scope, selected in (
            ("all", all_rows),
            ("pick", [row for row in all_rows if row.get("step_role") == "pickup"]),
            ("place", [row for row in all_rows if row.get("step_role") == "destination"]),
        ):
            summary_rows.append({"condition": condition, "scope": scope, **_summarize(selected)})

    for suffix, rows in (("runs", run_rows), ("summary", summary_rows)):
        path = output_dir / f"{args.prefix}_{suffix}.csv"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return 0

    plot_metrics = [
        "final_match_rate",
        "wrong_confident_rate",
        "intent_switch_count",
        "first_correct_sec",
        "commit_sec",
        "duration_sec",
    ]
    pick_runs = [row for row in run_rows if row["scope"] == "pick"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = {"baseline": "#F28E2B", "optimized": "#347DE1"}
    for axis, metric in zip(axes.flat, plot_metrics):
        label, direction = METRICS[metric]
        condition_order = ("baseline", "optimized")
        groups = [
            [row[metric] for row in pick_runs if row["condition"] == condition]
            for condition in condition_order
        ]
        means = [_mean(group) for group in groups]
        errors = [statistics.stdev(group) if len(group) > 1 else 0.0 for group in groups]
        bars = axis.bar(
            condition_order,
            means,
            yerr=errors,
            capsize=4,
            color=[colors[condition] for condition in condition_order],
        )
        arrow = "HIGHER IS BETTER  ↑" if direction == "higher" else "LOWER IS BETTER  ↓"
        axis.set_title("{}\n{}".format(label, arrow), fontsize=11)
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, labels=["{:.2f}".format(value) for value in means], padding=3)
        if metric in ("success_rate", "final_match_rate", "prediction_coverage"):
            axis.set_ylim(0.0, 1.15)
    baseline_count = len(args.baseline)
    optimized_count = len(args.optimized)
    if baseline_count > 1 or optimized_count > 1:
        sample_note = (
            "Mean +/- SD across {} baseline and {} optimized runs"
        ).format(baseline_count, optimized_count)
    else:
        sample_note = "One complete physical run per condition"
    fig.suptitle(
        "POMDP Layout Comparison - Pick Trials\n{}".format(sample_note),
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"{args.prefix}_pick.png", dpi=180)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
