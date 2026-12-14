#!/usr/bin/env python3
"""Compare analytical CASPER score metrics with physical pick outcomes."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_run(value):
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("run must be LABEL:TRIAL_CSV:EVALUATION_JSON")
    return tuple(parts)


def boolean(value):
    return str(value).strip().lower() == "true"


def number(value):
    return None if value in (None, "") else float(value)


def ranks(values):
    order = np.argsort(values)
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[order[end + 1]] == values[order[start]]:
            end += 1
        result[order[start:end + 1]] = 0.5 * (start + end) + 1.0
        start = end + 1
    return result


def correlation(x_values, y_values, ranked=False):
    if len(x_values) < 3:
        return None
    x_values = np.asarray(x_values, dtype=np.float64)
    y_values = np.asarray(y_values, dtype=np.float64)
    if ranked:
        x_values = ranks(x_values)
        y_values = ranks(y_values)
    if np.std(x_values) < 1e-12 or np.std(y_values) < 1e-12:
        return None
    return float(np.corrcoef(x_values, y_values)[0, 1])


def load_rows(run_specs):
    rows = []
    for label, trial_csv, evaluation_json in run_specs:
        with open(evaluation_json, encoding="utf-8") as handle:
            metrics = json.load(handle)["metrics"]
        first_by_target = metrics["target_mean_first_separable_progress"]
        score_by_target = metrics["target_mean_score_margin"]
        with open(trial_csv, newline="", encoding="utf-8") as handle:
            for trial in csv.DictReader(handle):
                if trial.get("step_role") != "pickup":
                    continue
                target_id = str(trial.get("target_candidate_ids") or "")
                if target_id not in first_by_target:
                    continue
                before_commit = boolean(trial.get("casper_first_confident_target_before_commit"))
                rows.append({
                    "run": label,
                    "target_candidate_id": target_id,
                    "target_name": trial.get("final_inferred_object_name") or target_id,
                    "predicted_first_separable_progress": float(first_by_target[target_id]),
                    "predicted_mean_score_margin": float(score_by_target[target_id]),
                    "observed_first_correct_confident_sec": (
                        number(trial.get("casper_first_confident_target_prediction_sec"))
                        if before_commit
                        else None
                    ),
                    "correct_confident_before_commit": before_commit,
                    "observed_commit_sec": number(trial.get("time_to_commit_sec")),
                    "wrong_confident_before_commit": number(
                        trial.get("casper_wrong_confident_before_commit_count")
                    ),
                    "intent_switches": number(trial.get("casper_intent_switch_count")),
                    "execution_success": boolean(trial.get("success")),
                    "failure_reason": trial.get("failure_reason") or "",
                })
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_summary(rows):
    observed = [row for row in rows if row["observed_first_correct_confident_sec"] is not None]
    first = [row["predicted_first_separable_progress"] for row in observed]
    margin = [row["predicted_mean_score_margin"] for row in observed]
    correct_time = [row["observed_first_correct_confident_sec"] for row in observed]
    commit = [row["observed_commit_sec"] for row in rows if row["observed_commit_sec"] is not None]
    commit_first = [
        row["predicted_first_separable_progress"]
        for row in rows if row["observed_commit_sec"] is not None
    ]
    return {
        "pick_trials": len(rows),
        "correct_confident_before_commit_trials": len(observed),
        "missed_before_commit_trials": len(rows) - len(observed),
        "first_separable_vs_first_correct_pearson": correlation(first, correct_time),
        "first_separable_vs_first_correct_spearman": correlation(first, correct_time, ranked=True),
        "score_margin_vs_first_correct_pearson": correlation(margin, correct_time),
        "score_margin_vs_first_correct_spearman": correlation(margin, correct_time, ranked=True),
        "first_separable_vs_commit_pearson": correlation(commit_first, commit),
        "first_separable_vs_commit_spearman": correlation(commit_first, commit, ranked=True),
    }


def plot(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    observed = [row for row in rows if row["observed_first_correct_confident_sec"] is not None]
    colors = {label: color for label, color in zip(
        sorted({row["run"] for row in rows}),
        ["#3478D4", "#F28E45", "#59A14F", "#B07AA1", "#E15759"],
    )}
    for row in observed:
        label = "{}:{}".format(row["run"], row["target_candidate_id"])
        axes[0].scatter(
            row["predicted_first_separable_progress"],
            row["observed_first_correct_confident_sec"],
            color=colors[row["run"]],
            s=55,
        )
        axes[0].annotate(label, (
            row["predicted_first_separable_progress"],
            row["observed_first_correct_confident_sec"],
        ), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axes[1].scatter(
            row["predicted_mean_score_margin"],
            row["observed_first_correct_confident_sec"],
            color=colors[row["run"]],
            s=55,
        )
        axes[1].annotate(label, (
            row["predicted_mean_score_margin"],
            row["observed_first_correct_confident_sec"],
        ), xytext=(4, 4), textcoords="offset points", fontsize=7)
    axes[0].set_xlabel("Predicted first-separable progress (lower is better)")
    axes[1].set_xlabel("Predicted mean score margin (higher is better)")
    for axis in axes:
        axis.set_ylabel("Observed first correct confident prediction (s)")
        axis.grid(alpha=0.25)
    fig.suptitle("CASPER Analytical Proxy vs Physical Intent-Inference Timing")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        required=True,
        help="LABEL:TRIAL_CSV:EVALUATION_JSON; may be repeated",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.run)
    if not rows:
        raise RuntimeError("no pickup rows matched the supplied evaluation files")
    summary = make_summary(rows)
    csv_path = output_dir / "casper_score_proxy_physical_rows.csv"
    summary_path = output_dir / "casper_score_proxy_summary.json"
    image_path = output_dir / "casper_score_proxy_vs_physical.png"
    write_csv(csv_path, rows)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    plot(image_path, rows)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Wrote {}".format(csv_path))
    print("Wrote {}".format(image_path))


if __name__ == "__main__":
    main()
