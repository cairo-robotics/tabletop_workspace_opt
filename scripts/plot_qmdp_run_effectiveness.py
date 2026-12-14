#!/usr/bin/env python3
"""Plot a concise diagnostic summary for one QMDP trial-analysis CSV."""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "teleop": "#2878B5",
    "auto": "#F28E2B",
    "first": "#2A9D8F",
    "commit": "#E9C46A",
    "complete": "#4D4D4D",
    "wrong": "#D1495B",
    "switch": "#7A5195",
}


def _float(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _bool(row, key):
    return str(row.get(key, "")).strip().lower() in ("1", "true", "yes")


def _short_label(row, place_index):
    if row.get("step_id") == "place_sandwich_item":
        return "Plate {}".format(place_index)
    name = str(row.get("final_inferred_object_name") or row.get("final_inferred_goal") or "Pick")
    name = name.replace("_grasp", "").replace("_", " ")
    return name.title()


def _mean(rows, key):
    values = [_float(row, key) for row in rows]
    return float(np.mean(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="QMDP Shared-Autonomy Run Diagnostics")
    parser.add_argument(
        "--subtitle",
        default=(
            "Single-run diagnostic: lower timing and error values are better; "
            "layout benefit requires paired optimized/unoptimized trials."
        ),
    )
    args = parser.parse_args()

    with open(args.csv_path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("No trial rows found in {}".format(args.csv_path))

    picks = [row for row in rows if row.get("step_id") == "select_sandwich_item"]
    places = [row for row in rows if row.get("step_id") == "place_sandwich_item"]
    place_index = 0
    labels = []
    for row in rows:
        if row.get("step_id") == "place_sandwich_item":
            place_index += 1
        labels.append(_short_label(row, place_index))

    success_rate = np.mean([_bool(row, "success") for row in rows])
    final_match_rate = np.mean(
        [_bool(row, "pomdp_precommit_final_matches_target") for row in rows]
    )
    pick_confident = sum(_float(row, "pomdp_precommit_confident_count") for row in picks)
    pick_wrong = sum(_float(row, "pomdp_precommit_wrong_confident_count") for row in picks)
    false_confident_rate = pick_wrong / pick_confident if pick_confident else 0.0

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.8,
        }
    )
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=0.07, right=0.97, top=0.82, bottom=0.10, hspace=0.38, wspace=0.24)
    ax_trials = fig.add_subplot(grid[0, 0])
    ax_pick = fig.add_subplot(grid[0, 1])
    ax_errors = fig.add_subplot(grid[1, 0])
    ax_control = fig.add_subplot(grid[1, 1])

    fig.suptitle(args.title, fontsize=20, fontweight="bold", y=0.965)
    fig.text(
        0.5,
        0.925,
        args.subtitle,
        ha="center",
        color="#555555",
        fontsize=10,
    )

    kpis = [
        ("Task success", "{:.0%}".format(success_rate), "#2A9D8F"),
        ("Final intent match", "{:.0%}".format(final_match_rate), "#2878B5"),
        ("Pick false-confident", "{:.1%}".format(false_confident_rate), "#D1495B"),
        ("Mean commit", "{:.2f} s".format(_mean(rows, "time_to_commit_sec")), "#F28E2B"),
    ]
    for idx, (label, value, color) in enumerate(kpis):
        x = 0.14 + idx * 0.235
        fig.text(x, 0.875, value, ha="center", fontsize=18, fontweight="bold", color=color)
        fig.text(x, 0.847, label, ha="center", fontsize=9, color="#555555")

    y = np.arange(len(rows))
    teleop = np.asarray([_float(row, "teleop_time_sec") for row in rows])
    autonomous = np.asarray([_float(row, "autonomous_time_sec") for row in rows])
    commits = np.asarray([_float(row, "time_to_commit_sec") for row in rows])
    ax_trials.barh(y, teleop, color=COLORS["teleop"], label="Teleop")
    ax_trials.barh(y, autonomous, left=teleop, color=COLORS["auto"], label="Autonomous")
    ax_trials.scatter(commits, y, marker="D", s=38, color="white", edgecolor="#222222", label="Commit", zorder=3)
    ax_trials.set_yticks(y, labels)
    ax_trials.invert_yaxis()
    ax_trials.set_xlabel("Time (s)")
    ax_trials.set_title("Task Completion Time")
    ax_trials.legend(frameon=False, ncols=3, fontsize=9, loc="lower right")

    pick_labels = [_short_label(row, 0) for row in picks]
    x = np.arange(len(picks))
    first = [_float(row, "pomdp_precommit_first_confident_target_prediction_sec") for row in picks]
    commit = [_float(row, "time_to_commit_sec") for row in picks]
    complete = [_float(row, "duration_sec") for row in picks]
    width = 0.24
    ax_pick.bar(x - width, first, width, color=COLORS["first"], label="First correct confident")
    ax_pick.bar(x, commit, width, color=COLORS["commit"], label="Commit")
    ax_pick.bar(x + width, complete, width, color=COLORS["complete"], label="Complete")
    ax_pick.set_xticks(x, pick_labels)
    ax_pick.set_ylabel("Time from trial start (s)")
    ax_pick.set_title("Pick Intent and Decision Timing")
    ax_pick.legend(frameon=False, fontsize=8)

    wrong = [_float(row, "pomdp_precommit_wrong_confident_count") for row in picks]
    switches = [_float(row, "pomdp_precommit_intent_switch_count") for row in picks]
    ax_errors.bar(x - width / 2, wrong, width, color=COLORS["wrong"], label="Wrong confident")
    ax_errors.bar(x + width / 2, switches, width, color=COLORS["switch"], label="Intent switches")
    ax_errors.set_xticks(x, pick_labels)
    ax_errors.set_ylabel("Count per trial")
    ax_errors.set_title("Pick Inference Errors")
    ax_errors.legend(frameon=False)
    for idx, value in enumerate(wrong):
        if value > 0:
            ax_errors.text(idx - width / 2, value + 0.35, str(int(value)), ha="center", color=COLORS["wrong"], fontweight="bold")

    groups = [picks, places]
    group_labels = ["Pick", "Place"]
    group_teleop = [_mean(group, "teleop_time_sec") for group in groups]
    group_auto = [_mean(group, "autonomous_time_sec") for group in groups]
    gx = np.arange(2)
    ax_control.bar(gx, group_teleop, color=COLORS["teleop"], label="Teleop")
    ax_control.bar(gx, group_auto, bottom=group_teleop, color=COLORS["auto"], label="Autonomous")
    ax_control.set_xticks(gx, group_labels)
    ax_control.set_ylabel("Mean time per trial (s)")
    ax_control.set_title("Control-Time Composition")
    ax_control.legend(frameon=False)
    for idx in range(2):
        total = group_teleop[idx] + group_auto[idx]
        ax_control.text(idx, total + 0.35, "{:.1f} s".format(total), ha="center", fontweight="bold")

    for axis in (ax_trials, ax_pick, ax_errors, ax_control):
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
