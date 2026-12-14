#!/usr/bin/env python3
"""Compare learned-Q and analytical-Q physical pick trials by target."""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np


COLORS = {"learned": "#347DE1", "analytical": "#F28E2B"}
METRICS = (
    (
        "pomdp_precommit_first_confident_target_prediction_sec",
        "First Correct Confident Prediction",
        "Time (s)",
    ),
    ("time_to_commit_sec", "Time to Commit", "Time (s)"),
    ("pomdp_precommit_wrong_confident_count", "Wrong Confident Predictions", "Count"),
    ("pomdp_precommit_intent_switch_count", "Intent Switches", "Count"),
)


def _float(row, key):
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _load_picks(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    picks = {}
    for row in rows:
        if row.get("step_id") != "select_sandwich_item":
            continue
        name = str(row.get("final_inferred_object_name") or "").strip()
        if not name:
            continue
        picks[name] = row
    return picks


def _pretty(name):
    return name.replace("_", " ").title()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", required=True, help="Learned-Q analysis CSV")
    parser.add_argument("--analytical", required=True, help="Analytical-Q analysis CSV")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default="")
    args = parser.parse_args()

    runs = {
        "learned": _load_picks(args.learned),
        "analytical": _load_picks(args.analytical),
    }
    target_order = ["bread_bottom", "cheese", "beef_patty", "bread_top"]
    targets = [
        name
        for name in target_order
        if all(name in rows for rows in runs.values())
    ]
    if not targets:
        raise SystemExit("No shared sandwich pick targets found")

    summary_rows = []
    for target in targets:
        for backend, rows in runs.items():
            row = rows[target]
            summary_rows.append(
                {
                    "target": target,
                    "backend": backend,
                    "first_correct_confident_sec": _float(
                        row, "pomdp_precommit_first_confident_target_prediction_sec"
                    ),
                    "time_to_commit_sec": _float(row, "time_to_commit_sec"),
                    "wrong_confident_count": _float(
                        row, "pomdp_precommit_wrong_confident_count"
                    ),
                    "intent_switch_count": _float(
                        row, "pomdp_precommit_intent_switch_count"
                    ),
                    "final_matches_target": row.get(
                        "pomdp_precommit_final_matches_target", ""
                    ),
                    "success": row.get("success", ""),
                }
            )

    summary_path = args.summary_output or os.path.splitext(args.output)[0] + ".csv"
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), facecolor="white")
    x = np.arange(len(targets))
    width = 0.36
    backends = ("learned", "analytical")

    for axis, (key, title, ylabel) in zip(axes.flat, METRICS):
        for offset, backend in zip((-width / 2.0, width / 2.0), backends):
            values = [_float(runs[backend][target], key) for target in targets]
            bars = axis.bar(
                x + offset,
                values,
                width,
                color=COLORS[backend],
                label="Learned Q" if backend == "learned" else "Analytical Q",
            )
            labels = ["{:.2f}".format(v) if "sec" in key else "{:.0f}".format(v) for v in values]
            axis.bar_label(bars, labels=labels, padding=3, fontsize=9)
        axis.set_xticks(x, [_pretty(target) for target in targets])
        axis.set_ylabel(ylabel)
        axis.set_title(title + "\nLOWER IS BETTER")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0, 0].legend(frameon=False, ncols=2)
    learned_first = np.mean(
        [
            _float(runs["learned"][target], METRICS[0][0])
            for target in targets
        ]
    )
    analytical_first = np.mean(
        [
            _float(runs["analytical"][target], METRICS[0][0])
            for target in targets
        ]
    )
    learned_commit = np.mean(
        [_float(runs["learned"][target], "time_to_commit_sec") for target in targets]
    )
    analytical_commit = np.mean(
        [_float(runs["analytical"][target], "time_to_commit_sec") for target in targets]
    )
    fig.suptitle(
        "Learned Q vs Analytical Q - Real-World Pick Trials",
        fontsize=19,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.94,
        (
            "Same seed-71 layout, one run per backend; target order differed. "
            "Mean first-correct: {:.2f}s vs {:.2f}s | Mean commit: {:.2f}s vs {:.2f}s"
        ).format(learned_first, analytical_first, learned_commit, analytical_commit),
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0.04, 0.98, 0.91))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(args.output)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
