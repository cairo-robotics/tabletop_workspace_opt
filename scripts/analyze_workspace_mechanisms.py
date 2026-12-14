#!/usr/bin/env python3
"""Explain target, failure, confusion, and geometry effects in the VLM study."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALGORITHMS = ("bayesian", "pomdp_learned_q")
CONDITIONS = ("random", "optimized")
TARGETS = tuple(range(7))


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) <= 1e-12 or np.std(ry) <= 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def commit_time(row, censor_sec=30.0):
    for sample in row["trajectory"]:
        if sample.get("selected_index") is not None:
            return float(sample["time_sec"])
    return float(censor_sec)


def failure_class(row):
    if row["task_success"]:
        return "success"
    if row["failure"] == "wrong_commit":
        return "wrong_commit"
    if row["timeout"]:
        return "timeout"
    return "other_failure"


def mean(rows, getter):
    return float(np.mean([getter(row) for row in rows]))


def layout_geometry(path):
    """Recompute geometry from actual random positions, not template metadata."""
    payload = json.load(open(path, encoding="utf-8"))
    ids = [str(value) for value in payload["candidate_ids"]]
    positions = np.asarray([
        payload["initial_positions"][candidate_id]["xy"] for candidate_id in ids
    ], dtype=float)
    radii = np.asarray(payload["radii_m"], dtype=float)
    start = np.asarray(payload.get("start_xy") or payload["plate_xy"], dtype=float)
    offsets = positions - start
    norms = np.linalg.norm(offsets, axis=1)
    directions = offsets / np.maximum(norms[:, None], 1e-12)
    angle_matrix = np.degrees(np.arccos(np.clip(directions @ directions.T, -1.0, 1.0)))
    np.fill_diagonal(angle_matrix, np.inf)
    corridor = float("inf")
    for target_index, target in enumerate(positions):
        segment = target - start
        segment_sq = max(float(segment @ segment), 1e-12)
        fractions = np.clip(((positions - start) @ segment) / segment_sq, 0.0, 1.0)
        closest = start + fractions[:, None] * segment
        distances = np.linalg.norm(positions - closest, axis=1)
        distances[target_index] = np.inf
        corridor = min(corridor, float(np.min(distances)))
    surface_clearance = min(
        float(np.linalg.norm(positions[i] - positions[j]) - radii[i] - radii[j])
        for i in range(len(positions)) for j in range(i + 1, len(positions))
    )
    start_distances = np.linalg.norm(offsets, axis=1)
    return {
        "min_start_angle_deg": float(np.min(angle_matrix)),
        "min_corridor_clearance_m": corridor,
        "min_surface_clearance_m": surface_clearance,
        "mean_start_distance_m": float(np.mean(start_distances)),
        "max_start_distance_m": float(np.max(start_distances)),
    }


def target_bootstrap(rows, algorithm, target_index, getter, rng, samples):
    per_layout = []
    for layout_index in range(10):
        optimized = [r for r in rows if r["layout_index"] == layout_index
                     and r["algorithm"] == algorithm
                     and r["target_index"] == target_index
                     and r["condition"] == "optimized"]
        random = [r for r in rows if r["layout_index"] == layout_index
                  and r["algorithm"] == algorithm
                  and r["target_index"] == target_index
                  and r["condition"] == "random"]
        per_layout.append(mean(optimized, getter) - mean(random, getter))
    per_layout = np.asarray(per_layout)
    sampled = rng.integers(0, 10, size=(samples, 10))
    boot = np.mean(per_layout[sampled], axis=1)
    return float(np.mean(per_layout)), [
        float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()
    input_dir = Path(args.input_dir).resolve()

    rows = []
    layout_payloads = {}
    for layout_index in range(10):
        payload = json.load(open(input_dir / "layout_pair_{:02d}.json".format(layout_index),
                                 encoding="utf-8"))
        layout_payloads[layout_index] = payload
        for row in payload["episodes"]:
            item = dict(row)
            item["layout_index"] = layout_index
            item["commit_time_capped_sec"] = commit_time(item)
            item["failure_class"] = failure_class(item)
            rows.append(item)
    if len(rows) != 1400:
        raise RuntimeError("expected 1400 episodes")

    names = {r["target_index"]: r["target_name"] for r in rows}
    rng = np.random.default_rng(args.seed)

    failures = {}
    for algorithm in ALGORITHMS:
        failures[algorithm] = {}
        for condition in CONDITIONS:
            subset = [r for r in rows if r["algorithm"] == algorithm
                      and r["condition"] == condition]
            counts = {name: sum(r["failure_class"] == name for r in subset)
                      for name in ("success", "wrong_commit", "timeout", "other_failure")}
            failures[algorithm][condition] = {
                "episodes": len(subset), "counts": counts,
                "rates": {key: value / len(subset) for key, value in counts.items()},
            }

    target_effects = {}
    metric_getters = {
        "intent_accuracy": lambda row: float(row["intent_correct"]),
        "task_success": lambda row: float(row["task_success"]),
        "commit_time_capped_sec": lambda row: row["commit_time_capped_sec"],
        "wrong_confident_time_sec": lambda row: float(row["wrong_confident_time_sec"]),
    }
    for algorithm in ALGORITHMS:
        target_effects[algorithm] = {}
        for target_index in TARGETS:
            target_effects[algorithm][str(target_index)] = {"target_name": names[target_index]}
            for metric, getter in metric_getters.items():
                optimized = [r for r in rows if r["algorithm"] == algorithm
                             and r["target_index"] == target_index
                             and r["condition"] == "optimized"]
                random = [r for r in rows if r["algorithm"] == algorithm
                          and r["target_index"] == target_index
                          and r["condition"] == "random"]
                difference, ci = target_bootstrap(
                    rows, algorithm, target_index, getter, rng, args.bootstrap_samples)
                target_effects[algorithm][str(target_index)][metric] = {
                    "random_mean": mean(random, getter),
                    "optimized_mean": mean(optimized, getter),
                    "optimized_minus_random": difference,
                    "cluster_bootstrap_ci95": ci,
                }

    confusion = {}
    for algorithm in ALGORITHMS:
        confusion[algorithm] = {}
        for condition in CONDITIONS:
            matrix = np.zeros((7, 8), dtype=int)
            subset = [r for r in rows if r["algorithm"] == algorithm
                      and r["condition"] == condition]
            for row in subset:
                selected = row["selected_index"]
                matrix[row["target_index"], 7 if selected is None else int(selected)] += 1
            confusion[algorithm][condition] = matrix.tolist()

    geometry = []
    for layout_index in range(10):
        random_path = Path(layout_payloads[layout_index]["random_layout"])
        geometry.append({
            "layout_index": layout_index,
            **layout_geometry(random_path),
        })

    layout_outcomes = {}
    for algorithm in ALGORITHMS:
        layout_outcomes[algorithm] = []
        for layout_index in range(10):
            random = [r for r in rows if r["layout_index"] == layout_index
                      and r["algorithm"] == algorithm and r["condition"] == "random"]
            optimized = [r for r in rows if r["layout_index"] == layout_index
                         and r["algorithm"] == algorithm and r["condition"] == "optimized"]
            layout_outcomes[algorithm].append({
                "layout_index": layout_index,
                "random_intent_accuracy": mean(random, lambda r: float(r["intent_correct"])),
                "random_commit_time_sec": mean(random, lambda r: r["commit_time_capped_sec"]),
                "random_wrong_confident_time_sec": mean(
                    random, lambda r: float(r["wrong_confident_time_sec"])),
                "effect_intent_accuracy": mean(optimized, lambda r: float(r["intent_correct"]))
                - mean(random, lambda r: float(r["intent_correct"])),
                "effect_commit_time_sec": mean(optimized, lambda r: r["commit_time_capped_sec"])
                - mean(random, lambda r: r["commit_time_capped_sec"]),
            })

    features = [key for key in geometry[0] if key != "layout_index"]
    outcomes = ("random_intent_accuracy", "random_commit_time_sec",
                "random_wrong_confident_time_sec")
    geometry_correlations = {}
    for algorithm in ALGORITHMS:
        geometry_correlations[algorithm] = []
        for feature in features:
            x = [row[feature] for row in geometry]
            for outcome in outcomes:
                y = [row[outcome] for row in layout_outcomes[algorithm]]
                geometry_correlations[algorithm].append({
                    "feature": feature, "outcome": outcome,
                    "spearman_rho": spearman(x, y), "layouts": 10,
                    "interpretation": "exploratory; no multiplicity-adjusted inference",
                })
        geometry_correlations[algorithm].sort(
            key=lambda item: abs(item["spearman_rho"] or 0.0), reverse=True)

    report = {
        "schema_version": 1,
        "episodes": len(rows),
        "failure_breakdown": failures,
        "target_effects": target_effects,
        "confusion_matrices": confusion,
        "confusion_columns": [names[i] for i in TARGETS] + ["no_commit"],
        "layout_geometry": geometry,
        "layout_outcomes": layout_outcomes,
        "geometry_correlations": geometry_correlations,
        "geometry_analysis_status": "exploratory because there are only 10 layout clusters",
    }
    report_path = input_dir / "mechanism_analysis.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    csv_path = input_dir / "episode_level_analysis.csv"
    fields = ["layout_index", "algorithm", "condition", "target_index", "target_name",
              "repetition", "seed", "intent_correct", "task_success", "failure_class",
              "selected_index", "commit_time_capped_sec", "completion_time_sec",
              "wrong_confident_time_sec", "path_length_m", "joystick_effort_step_m"]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    x = np.arange(7)
    width = 0.36
    for row_index, algorithm in enumerate(ALGORITHMS):
        accuracy_random = [target_effects[algorithm][str(i)]["intent_accuracy"]["random_mean"] * 100
                           for i in TARGETS]
        accuracy_opt = [target_effects[algorithm][str(i)]["intent_accuracy"]["optimized_mean"] * 100
                        for i in TARGETS]
        ax = axes[row_index, 0]
        ax.bar(x - width / 2, accuracy_random, width, label="Random", color="#8A94A6")
        ax.bar(x + width / 2, accuracy_opt, width, label="Optimized", color="#1976D2")
        ax.set_xticks(x, [names[i].replace("_", "\n") for i in TARGETS])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Intent accuracy (%)")
        ax.set_title("Bayesian SA" if algorithm == "bayesian" else "POMDP + learned-Q SA")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)

        categories = ("wrong_commit", "timeout", "other_failure")
        ax = axes[row_index, 1]
        bottom = np.zeros(2)
        for category, color in zip(categories, ("#D95F02", "#7570B3", "#BDBDBD")):
            values = [failures[algorithm][condition]["rates"][category] * 100
                      for condition in CONDITIONS]
            ax.bar([0, 1], values, bottom=bottom, label=category.replace("_", " "), color=color)
            bottom += values
        ax.set_xticks([0, 1], ["Random", "Optimized"])
        ax.set_ylabel("Failure rate (%)")
        ax.set_ylim(0, max(35, float(np.max(bottom)) + 5))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Target heterogeneity and failure mechanisms", fontweight="bold")
    figure_path = input_dir / "mechanism_summary.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")

    print(json.dumps({
        "report": str(report_path), "csv": str(csv_path), "figure": str(figure_path),
        "top_geometry_correlations": {
            algorithm: geometry_correlations[algorithm][:5] for algorithm in ALGORITHMS},
    }, indent=2))


if __name__ == "__main__":
    main()
