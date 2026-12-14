#!/usr/bin/env python3
"""Algorithm-independent layout observability sweep with held-out decoders.

The geometry metrics use only object positions, object radii, and the common
start pose.  No decoder outcome is used to construct or tune the metrics.
Synthetic noisy early-motion traces are then evaluated by a memoryless nearest-
direction decoder and a temporally filtered Bayesian decoder.
"""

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


IDS = tuple(str(value) for value in range(30, 37))


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm <= 1e-12 else vector / norm


def load_layout(path, key):
    payload = json.load(open(path, encoding="utf-8"))
    positions = payload[key]
    ids = [candidate_id for candidate_id in IDS if candidate_id in positions]
    xy = np.asarray([positions[candidate_id]["xy"] for candidate_id in ids], dtype=float)
    radii_by_id = {
        str(candidate_id): float(radius)
        for candidate_id, radius in zip(
            payload.get("candidate_ids", IDS),
            payload.get("radii_m", [0.035] * len(IDS)))
    }
    radii = np.asarray([radii_by_id.get(candidate_id, 0.035) for candidate_id in ids])
    start = np.asarray(payload.get("start_xy", payload.get("plate_xy", [0.4, -0.3])), dtype=float)
    return ids, xy, radii, start


def angle_deg(first, second):
    cosine = float(np.clip(np.dot(unit(first), unit(second)), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def point_segment_distance(point, first, second):
    delta = second - first
    denom = float(np.dot(delta, delta))
    if denom <= 1e-12:
        return float(np.linalg.norm(point - first))
    alpha = float(np.clip(np.dot(point - first, delta) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (first + alpha * delta)))


def softmax(values):
    values = np.asarray(values, dtype=float)
    exponentials = np.exp(values - float(np.max(values)))
    return exponentials / float(np.sum(exponentials))


def normalized_entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) <= 1:
        return 0.0
    return float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)))
                 / math.log(len(probabilities)))


def geometry_metrics(xy, radii, start, rationality, progress_values,
                     confidence_threshold, margin_threshold):
    directions = np.asarray([unit(goal - start) for goal in xy])
    target_min_angles = []
    target_endpoint_margins = []
    target_corridor_clearances = []
    information = []
    first_separable = []
    for target_index, target in enumerate(xy):
        distractors = [index for index in range(len(xy)) if index != target_index]
        angles = [angle_deg(directions[target_index], directions[index]) for index in distractors]
        target_min_angles.append(min(angles))
        endpoint = start + 0.20 * (target - start)
        target_distance = float(np.linalg.norm(target - endpoint))
        target_endpoint_margins.append(min(
            float(np.linalg.norm(xy[index] - endpoint)) - target_distance
            for index in distractors))
        target_corridor_clearances.append(min(
            point_segment_distance(xy[index], start, target)
            - radii[index] - 0.02
            for index in distractors))
        separable = 1.0
        for progress in progress_values:
            early_endpoint = start + progress * (target - start)
            motion = unit(early_endpoint - start)
            scores = [
                rationality * float(np.dot(motion, unit(goal - early_endpoint)))
                for goal in xy
            ]
            belief = softmax(scores)
            information.append(1.0 - normalized_entropy(belief))
            order = np.sort(belief)[::-1]
            if (separable == 1.0 and int(np.argmax(belief)) == target_index
                    and order[0] >= confidence_threshold
                    and order[0] - order[1] >= margin_threshold):
                separable = float(progress)
        first_separable.append(separable)
    target_min_angles = np.asarray(target_min_angles)
    information = np.asarray(information)
    first_separable = np.asarray(first_separable)
    return {
        "minimum_start_angle_deg": float(np.min(target_min_angles)),
        "mean_target_min_angle_deg": float(np.mean(target_min_angles)),
        "mean_endpoint_margin_m": float(np.mean(target_endpoint_margins)),
        "worst_endpoint_margin_m": float(np.min(target_endpoint_margins)),
        "mean_corridor_clearance_m": float(np.mean(target_corridor_clearances)),
        "worst_corridor_clearance_m": float(np.min(target_corridor_clearances)),
        "mean_information_proxy": float(np.mean(information)),
        "mean_first_separable_progress": float(np.mean(first_separable)),
        "worst_first_separable_progress": float(np.max(first_separable)),
        "observability_score": float(
            0.50 * np.mean(information)
            + 0.25 * (1.0 - np.mean(first_separable))
            + 0.25 * (1.0 - np.max(first_separable))),
    }


def simulate_trace(xy, start, target_index, rng, args):
    target = xy[target_index]
    position = start.copy()
    bias = rng.normal(0.0, args.direction_bias_sd_rad)
    correlated = 0.0
    traces = []
    for step in range(args.steps):
        desired = unit(target - position)
        base_angle = math.atan2(desired[1], desired[0])
        innovation = rng.normal(0.0, args.direction_noise_sd_rad)
        correlated = (args.direction_correlation * correlated
                      + math.sqrt(1.0 - args.direction_correlation ** 2) * innovation)
        angle = base_angle + bias + correlated
        direction = np.asarray([math.cos(angle), math.sin(angle)])
        position = position + args.step_m * direction
        traces.append((position.copy(), direction.copy()))
    return traces


def evaluate_decoder(xy, start, target_index, traces, decoder, args):
    belief = np.ones(len(xy), dtype=float) / len(xy)
    commit_candidate = None
    commit_steps = 0
    selected = None
    final_top = None
    first_correct = None
    wrong_confident = 0
    for step_index, (position, direction) in enumerate(traces, start=1):
        scores = np.asarray([
            args.rationality * float(np.dot(direction, unit(goal - position)))
            for goal in xy
        ])
        likelihood = softmax(scores)
        if decoder == "nearest_direction":
            belief = likelihood
        elif decoder == "bayesian":
            uniform = np.ones(len(xy), dtype=float) / len(xy)
            posterior = (args.belief_stickiness * belief
                         + (1.0 - args.belief_stickiness) * uniform) * likelihood
            belief = posterior / float(np.sum(posterior))
        else:
            raise ValueError(decoder)
        order = np.sort(belief)[::-1]
        top = int(np.argmax(belief))
        final_top = top
        confident = bool(
            order[0] >= args.confidence_threshold
            and order[0] - order[1] >= args.margin_threshold)
        if confident and top == target_index and first_correct is None:
            first_correct = step_index
        wrong_confident += int(confident and top != target_index)
        if confident:
            if commit_candidate == top:
                commit_steps += 1
            else:
                commit_candidate = top
                commit_steps = 1
            if commit_steps >= args.commit_steps and selected is None:
                selected = top
        else:
            commit_candidate = None
            commit_steps = 0
    return {
        "correct": float(selected == target_index),
        "final_top_correct": float(final_top == target_index),
        "committed": float(selected is not None),
        "first_correct_step_capped": float(first_correct or args.steps),
        "wrong_confident_fraction": float(wrong_confident) / args.steps,
    }


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1) + 1.0
        index = end
    return ranks


def correlation(x, y, rank=False):
    x = rankdata(x) if rank else np.asarray(x, dtype=float)
    y = rankdata(y) if rank else np.asarray(y, dtype=float)
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument("--step-m", type=float, default=0.012)
    parser.add_argument("--direction-noise-sd-rad", type=float, default=0.20)
    parser.add_argument("--direction-bias-sd-rad", type=float, default=0.10)
    parser.add_argument("--direction-correlation", type=float, default=0.85)
    parser.add_argument("--rationality", type=float, default=8.0)
    parser.add_argument("--belief-stickiness", type=float, default=0.98)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--commit-steps", type=int, default=8)
    parser.add_argument("--named-layout", action="append", default=[],
                        help="label:path:key (may be repeated)")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    layouts = [
        (item["layout_id"], (manifest_path.parent / item["file"]).resolve(), "initial_positions")
        for item in manifest["layouts"]
    ]
    for specification in args.named_layout:
        label, path, key = specification.split(":", 2)
        layouts.append((label, Path(path).resolve(), key))

    rng = np.random.default_rng(args.seed)
    rows = []
    for layout_id, path, key in layouts:
        ids, xy, radii, start = load_layout(path, key)
        metrics = geometry_metrics(
            xy, radii, start, args.rationality,
            np.asarray([0.05, 0.10, 0.15, 0.20, 0.30]),
            args.confidence_threshold, args.margin_threshold)
        decoder_values = {
            decoder: {metric: [] for metric in (
                "correct", "final_top_correct", "committed", "first_correct_step_capped",
                "wrong_confident_fraction")}
            for decoder in ("nearest_direction", "bayesian")
        }
        for target_index in range(len(ids)):
            for _ in range(args.repetitions):
                trace = simulate_trace(xy, start, target_index, rng, args)
                for decoder in decoder_values:
                    result = evaluate_decoder(
                        xy, start, target_index, trace, decoder, args)
                    for metric, value in result.items():
                        decoder_values[decoder][metric].append(value)
        row = {
            "layout_id": layout_id,
            "layout_path": str(path),
            "target_count": len(ids),
            **metrics,
        }
        for decoder, values in decoder_values.items():
            for metric, samples in values.items():
                row[decoder + "_" + metric] = float(np.mean(samples))
        rows.append(row)

    metric_names = [
        "minimum_start_angle_deg", "mean_target_min_angle_deg",
        "mean_endpoint_margin_m", "worst_endpoint_margin_m",
        "mean_corridor_clearance_m", "worst_corridor_clearance_m",
        "mean_information_proxy", "mean_first_separable_progress",
        "worst_first_separable_progress", "observability_score"]
    outcomes = [
        decoder + "_" + outcome
        for decoder in ("nearest_direction", "bayesian")
        for outcome in ("correct", "final_top_correct", "first_correct_step_capped",
                        "wrong_confident_fraction")]
    correlations = {}
    for metric in metric_names:
        correlations[metric] = {}
        x = [row[metric] for row in rows if row["layout_id"].startswith("random_")]
        for outcome in outcomes:
            y = [row[outcome] for row in rows if row["layout_id"].startswith("random_")]
            correlations[metric][outcome] = {
                "pearson_r": correlation(x, y),
                "spearman_rho": correlation(x, y, rank=True),
            }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "layout_observability_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "schema_version": 1,
        "design": "algorithm-independent geometry metrics evaluated on held-out decoders",
        "random_layouts": len(manifest["layouts"]),
        "named_layouts": len(layouts) - len(manifest["layouts"]),
        "targets_per_layout": len(IDS),
        "repetitions_per_target": args.repetitions,
        "noise": {
            "direction_sd_rad": args.direction_noise_sd_rad,
            "bias_sd_rad": args.direction_bias_sd_rad,
            "correlation": args.direction_correlation,
        },
        "metric_construction_note": (
            "Geometry metrics are computed before decoder simulation and are not "
            "fit to decoder outcomes."),
        "correlations_random_layouts_only": correlations,
        "layouts": rows,
    }
    report_path = output_dir / "layout_observability_sweep.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    random_rows = [row for row in rows if row["layout_id"].startswith("random_")]
    for axis, decoder in zip(axes, ("nearest_direction", "bayesian")):
        axis.scatter(
            [row["mean_target_min_angle_deg"] for row in random_rows],
            [row[decoder + "_first_correct_step_capped"] for row in random_rows],
            color="#7f8b9b", alpha=0.72, label="Random layouts")
        for row, color, marker in [(row, "#d95f02", "s") for row in rows if row["layout_id"] == "naive"] + [
                (row, "#1976d2", "*") for row in rows if row["layout_id"] == "optimized"]:
            axis.scatter(row["mean_target_min_angle_deg"],
                         row[decoder + "_first_correct_step_capped"],
                         color=color, marker=marker, s=110, label=row["layout_id"].title())
        rho = correlations["mean_target_min_angle_deg"][
            decoder + "_first_correct_step_capped"]["spearman_rho"]
        axis.set_title("{}\nSpearman ρ = {:.2f}".format(
            "Memoryless direction" if decoder == "nearest_direction" else "Bayesian", rho))
        axis.set_xlabel("Mean target minimum start-angle separation (deg)")
        axis.set_ylabel("First correct confident inference (step; capped)")
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center",
               bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False)
    fig.suptitle("Does environment geometry predict held-out intent-inference speed?",
                 fontweight="bold")
    figure_path = output_dir / "observability_transfer.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({
        "report": str(report_path), "csv": str(csv_path),
        "figure": str(figure_path), "layouts": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
