#!/usr/bin/env python3
"""Replay physical trajectory primitives through candidate CASPER layouts."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from casper_offline_common import load_layout, read_jsonl, trajectory_points, transplant_trajectory
from optimize_casper_layout_offline import (
    candidate_probabilities,
    candidate_motion_score,
    corridor_metrics,
    normalized_entropy,
    object_xy,
    task_stages,
)


def parse_layout(value):
    parts = value.split(":", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("layout must be LABEL:LAYOUT_JSON")
    return tuple(parts)


def parse_physical(value):
    parts = value.split(":", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("physical trial input must be LABEL:TRIAL_ANALYSIS_CSV")
    return tuple(parts)


def percentile(values, quantile):
    return float(np.quantile(values, quantile)) if values else None


def mean(values):
    return float(np.mean(values)) if values else None


def score_arguments(calibration, args):
    weights = calibration["weights"]
    recommended = calibration.get("recommended_optimizer_arguments") or {}
    threshold = recommended.get("required_target_probability")
    if threshold is None:
        threshold = (calibration.get("out_of_fold_probability_threshold") or {}).get("threshold")
    if threshold is None:
        raise ValueError("calibration JSON has no required target-probability threshold")
    return SimpleNamespace(
        score_alignment_weight=float(weights["alignment"]),
        score_progress_weight=float(weights["progress"]),
        score_endpoint_weight=float(weights["gated_endpoint_proximity"]),
        score_corridor_weight=float(weights["negative_corridor_penalty"]),
        score_displacement_gate_m=args.score_displacement_gate_m,
        score_endpoint_scale_m=args.score_endpoint_scale_m,
        endpoint_margin_scale_m=args.endpoint_margin_scale_m,
        trajectory_corridor_radius_m=args.trajectory_corridor_radius_m,
        corridor_projection_min=args.corridor_projection_min,
        corridor_projection_max=args.corridor_projection_max,
        object_radius_m=args.object_radius_m,
        required_target_probability=float(threshold),
    )


def corridor_intrusion(active_objects, start_xy, score_args):
    metrics = corridor_metrics(active_objects, start_xy, score_args)
    output = defaultdict(float)
    for crossing in metrics["corridor_crossings"]:
        output[str(crossing["target_candidate_id"])] += float(crossing["intrusion_m"])
    return output


def replay_primitive(layout_label, positions, objects_by_id, start_xy, target_id,
                     active_ids, primitive, score_args, args):
    history = transplant_trajectory(primitive, start_xy, positions[target_id])
    points = trajectory_points(history)
    if len(points) < 2:
        return None
    source_distance = max(float(primitive.get("source_goal_distance_m") or 0.0), 1e-9)
    target_distance = math.hypot(
        positions[target_id][0] - start_xy[0],
        positions[target_id][1] - start_xy[1],
    )
    time_scale = target_distance / source_distance if args.time_scale_mode == "distance" else 1.0
    active_objects = [objects_by_id[candidate_id] for candidate_id in active_ids]
    intrusion = corridor_intrusion(active_objects, start_xy, score_args)
    threshold = score_args.required_target_probability
    margins = []
    target_probability_rows = []
    entropy_rows = []
    crossing_time = None
    crossing_progress = None
    for x_value, y_value, _z_value, stamp in points:
        endpoint = (x_value, y_value)
        displacement = math.hypot(endpoint[0] - start_xy[0], endpoint[1] - start_xy[1])
        if displacement < args.min_displacement_m:
            continue
        scores = {}
        for candidate_id in active_ids:
            scores[candidate_id], _terms = candidate_motion_score(
                start_xy,
                endpoint,
                positions[candidate_id],
                intrusion[candidate_id],
                score_args,
            )
        best_other = max(scores[candidate_id] for candidate_id in active_ids if candidate_id != target_id)
        margin = scores[target_id] - best_other
        belief = candidate_probabilities(scores)
        target_probability = belief[target_id]
        entropy = normalized_entropy(belief)
        elapsed = max(0.0, stamp * time_scale)
        margins.append((elapsed, margin, displacement / max(target_distance, 1e-9)))
        target_probability_rows.append(target_probability)
        entropy_rows.append(entropy)
        if crossing_time is None and target_probability >= threshold:
            crossing_time = elapsed
            crossing_progress = margins[-1][2]

    duration = max(0.0, points[-1][3] * time_scale)
    if crossing_time is None:
        predicted_decision = duration + args.api_latency_sec + args.missed_decision_penalty_sec
        missed = True
    else:
        trigger_time = (
            math.ceil(crossing_time / args.trigger_interval_sec) * args.trigger_interval_sec
            if args.trigger_interval_sec > 0.0
            else crossing_time
        )
        predicted_decision = trigger_time + args.api_latency_sec
        missed = False
    return {
        "layout": layout_label,
        "target_candidate_id": target_id,
        "active_candidate_ids": "|".join(active_ids),
        "primitive_id": primitive.get("primitive_id") or "",
        "source_target_candidate_id": primitive.get("target_candidate_id") or "",
        "source_duration_sec": float(primitive.get("duration_sec") or 0.0),
        "time_scale": time_scale,
        "replayed_duration_sec": duration,
        "target_probability_threshold": threshold,
        "threshold_crossing_sec": crossing_time,
        "threshold_crossing_progress": crossing_progress,
        "predicted_decision_sec": predicted_decision,
        "missed_threshold": missed,
        "margin_max": max((row[1] for row in margins), default=None),
        "margin_final": margins[-1][1] if margins else None,
        "target_probability_max": max(target_probability_rows, default=None),
        "target_probability_final": target_probability_rows[-1] if target_probability_rows else None,
        "normalized_entropy_mean": mean(entropy_rows),
    }


def evaluate_layout(label, path, primitives, score_args, args):
    _raw, objects, start_xy = load_layout(path, args.object_radius_m)
    positions = {str(item["candidate_id"]): object_xy(item) for item in objects}
    objects_by_id = {str(item["candidate_id"]): item for item in objects}
    stages = task_stages(sorted(positions, key=int), args.target_sequence)
    by_target = defaultdict(list)
    for primitive in primitives:
        by_target[str(primitive.get("target_candidate_id") or "")].append(primitive)

    rows = []
    missing_targets = []
    for target_id, active_ids in stages:
        selected = by_target[target_id]
        if args.primitives_per_target > 0:
            selected = selected[:args.primitives_per_target]
        if not selected:
            missing_targets.append(target_id)
            continue
        for primitive in selected:
            row = replay_primitive(
                label,
                positions,
                objects_by_id,
                start_xy,
                target_id,
                active_ids,
                primitive,
                score_args,
                args,
            )
            if row is not None:
                rows.append(row)

    target_metrics = {}
    for target_id, _active_ids in stages:
        target_rows = [row for row in rows if row["target_candidate_id"] == target_id]
        decisions = [row["predicted_decision_sec"] for row in target_rows]
        successful = [row for row in target_rows if not row["missed_threshold"]]
        target_metrics[target_id] = {
            "primitives": len(target_rows),
            "threshold_success_rate": len(successful) / float(len(target_rows)) if target_rows else 0.0,
            "predicted_decision_mean_sec": mean(decisions),
            "predicted_decision_p90_sec": percentile(decisions, 0.90),
            "crossing_progress_mean": mean([
                row["threshold_crossing_progress"] for row in successful
            ]),
        }
    decisions = [row["predicted_decision_sec"] for row in rows]
    return rows, {
        "layout": label,
        "layout_path": str(Path(path).expanduser().resolve()),
        "plate_xy": list(start_xy),
        "target_sequence": [target_id for target_id, _active_ids in stages],
        "active_candidate_ids_by_stage": [active_ids for _target_id, active_ids in stages],
        "trajectory_replays": len(rows),
        "missing_primitive_targets": missing_targets,
        "threshold_success_rate": (
            sum(not row["missed_threshold"] for row in rows) / float(len(rows)) if rows else 0.0
        ),
        "predicted_decision_mean_sec": mean(decisions),
        "predicted_decision_p90_sec": percentile(decisions, 0.90),
        "worst_target_mean_sec": max(
            (value["predicted_decision_mean_sec"] for value in target_metrics.values()
             if value["predicted_decision_mean_sec"] is not None),
            default=None,
        ),
        "targets": target_metrics,
    }


def write_csv(path, rows):
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(path, summaries):
    labels = list(summaries)
    target_ids = []
    for summary in summaries.values():
        for target_id in summary["target_sequence"]:
            if target_id not in target_ids:
                target_ids.append(target_id)
    x_values = np.arange(len(target_ids))
    width = 0.8 / max(1, len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for index, label in enumerate(labels):
        summary = summaries[label]
        offset = (index - (len(labels) - 1) / 2.0) * width
        means = [summary["targets"].get(target_id, {}).get("predicted_decision_mean_sec") or 0.0 for target_id in target_ids]
        success = [summary["targets"].get(target_id, {}).get("threshold_success_rate") or 0.0 for target_id in target_ids]
        axes[0].bar(x_values + offset, means, width=width, label=label)
        axes[1].bar(x_values + offset, success, width=width, label=label)
    axes[0].set_title("Predicted Decision Time (lower is better)")
    axes[0].set_ylabel("Seconds")
    axes[1].set_title("Trajectory Threshold Success (higher is better)")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0.0, 1.08)
    for axis in axes:
        axis.set_xticks(x_values)
        axis.set_xticklabels(target_ids)
        axis.set_xlabel("Target candidate ID")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle("CASPER Physical-Trajectory Counterfactual Replay")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_physical(paths):
    output = {}
    for label, path in paths:
        by_target = defaultdict(list)
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("step_role") != "pickup":
                    continue
                if str(row.get("casper_first_confident_target_before_commit")).lower() != "true":
                    continue
                target_id = str(row.get("target_candidate_ids") or "")
                value = row.get("casper_first_confident_target_prediction_sec")
                if target_id and value not in (None, ""):
                    by_target[target_id].append(float(value))
        output[label] = {
            "trial_analysis_csv": str(Path(path).expanduser().resolve()),
            "mean_first_correct_confident_sec": mean([
                value for values in by_target.values() for value in values
            ]),
            "targets": {
                target_id: {"trials": len(values), "mean_first_correct_confident_sec": mean(values)}
                for target_id, values in sorted(by_target.items())
            },
        }
    return output


def physical_validation(summaries, physical):
    pairs = []
    for label, observed in physical.items():
        if label not in summaries:
            continue
        for target_id, target_observed in observed["targets"].items():
            predicted = summaries[label]["targets"].get(target_id)
            if predicted and predicted["predicted_decision_mean_sec"] is not None:
                pairs.append({
                    "layout": label,
                    "target_candidate_id": target_id,
                    "predicted_sec": predicted["predicted_decision_mean_sec"],
                    "observed_sec": target_observed["mean_first_correct_confident_sec"],
                })
    correlation = None
    if len(pairs) >= 3:
        x_values = [row["predicted_sec"] for row in pairs]
        y_values = [row["observed_sec"] for row in pairs]
        if np.std(x_values) > 1e-12 and np.std(y_values) > 1e-12:
            correlation = float(np.corrcoef(x_values, y_values)[0, 1])

    directional = []
    labels = list(summaries)
    if len(labels) == 2 and all(label in physical for label in labels):
        first, second = labels
        common = sorted(
            set(summaries[first]["targets"])
            & set(summaries[second]["targets"])
            & set(physical[first]["targets"])
            & set(physical[second]["targets"]),
            key=int,
        )
        for target_id in common:
            predicted_delta = (
                summaries[second]["targets"][target_id]["predicted_decision_mean_sec"]
                - summaries[first]["targets"][target_id]["predicted_decision_mean_sec"]
            )
            observed_delta = (
                physical[second]["targets"][target_id]["mean_first_correct_confident_sec"]
                - physical[first]["targets"][target_id]["mean_first_correct_confident_sec"]
            )
            directional.append({
                "target_candidate_id": target_id,
                "predicted_delta_second_minus_first_sec": predicted_delta,
                "observed_delta_second_minus_first_sec": observed_delta,
                "direction_matches": predicted_delta * observed_delta > 0.0,
            })
    return {
        "pairs": pairs,
        "predicted_vs_observed_pearson": correlation,
        "layout_order": list(summaries),
        "directional_comparison": directional,
        "direction_match_rate": (
            sum(row["direction_matches"] for row in directional) / float(len(directional))
            if directional else None
        ),
    }


def plot_validation(path, summaries, physical):
    labels = [label for label in summaries if label in physical]
    if not labels:
        return
    targets = sorted(
        set.intersection(*[
            set(summaries[label]["targets"]) & set(physical[label]["targets"])
            for label in labels
        ]),
        key=int,
    )
    fig, axes = plt.subplots(1, len(labels), figsize=(7 * len(labels), 5.5), squeeze=False)
    x_values = np.arange(len(targets))
    for axis, label in zip(axes[0], labels):
        predicted = [summaries[label]["targets"][target]["predicted_decision_mean_sec"] for target in targets]
        observed = [physical[label]["targets"][target]["mean_first_correct_confident_sec"] for target in targets]
        axis.bar(x_values - 0.18, predicted, width=0.36, label="trajectory replay", color="#3478D4")
        axis.bar(x_values + 0.18, observed, width=0.36, label="physical", color="#F28E45")
        axis.set_xticks(x_values)
        axis.set_xticklabels(targets)
        axis.set_xlabel("Target candidate ID")
        axis.set_ylabel("First correct confident prediction (s)")
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle("CASPER Trajectory Replay Validation")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", action="append", type=parse_layout, required=True)
    parser.add_argument("--physical-trial", action="append", type=parse_physical, default=[])
    parser.add_argument("--trajectory-library", required=True)
    parser.add_argument("--calibration-json", required=True)
    parser.add_argument("--target-sequence", default="30,34,31,35")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--primitives-per-target", type=int, default=0)
    parser.add_argument("--time-scale-mode", choices=("none", "distance"), default="distance")
    parser.add_argument("--api-latency-sec", type=float, default=2.30)
    parser.add_argument("--trigger-interval-sec", type=float, default=1.0)
    parser.add_argument("--min-displacement-m", type=float, default=0.015)
    parser.add_argument("--missed-decision-penalty-sec", type=float, default=5.0)
    parser.add_argument("--score-displacement-gate-m", type=float, default=0.05)
    parser.add_argument("--score-endpoint-scale-m", type=float, default=0.50)
    parser.add_argument("--endpoint-margin-scale-m", type=float, default=0.10)
    parser.add_argument("--trajectory-corridor-radius-m", type=float, default=0.035)
    parser.add_argument("--corridor-projection-min", type=float, default=0.05)
    parser.add_argument("--corridor-projection-max", type=float, default=0.95)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    args = parser.parse_args()
    args.target_sequence = [value.strip() for value in args.target_sequence.split(",") if value.strip()]
    if not args.target_sequence:
        raise ValueError("--target-sequence cannot be empty")
    if min(args.api_latency_sec, args.trigger_interval_sec, args.min_displacement_m,
           args.missed_decision_penalty_sec) < 0.0:
        raise ValueError("timing and displacement parameters must be non-negative")

    with open(args.calibration_json, encoding="utf-8") as handle:
        calibration = json.load(handle)
    score_args = score_arguments(calibration, args)
    primitives = read_jsonl([args.trajectory_library])
    if not primitives:
        raise RuntimeError("trajectory library is empty")

    all_rows = []
    summaries = {}
    for label, layout_path in args.layout:
        rows, summary = evaluate_layout(label, layout_path, primitives, score_args, args)
        all_rows.extend(rows)
        summaries[label] = summary
    output = {
        "version": "casper_physical_trajectory_replay_v1",
        "trajectory_library": str(Path(args.trajectory_library).expanduser().resolve()),
        "calibration_json": str(Path(args.calibration_json).expanduser().resolve()),
        "score_weights": {
            "alignment": score_args.score_alignment_weight,
            "progress": score_args.score_progress_weight,
            "endpoint": score_args.score_endpoint_weight,
            "corridor": score_args.score_corridor_weight,
        },
        "target_probability_threshold": score_args.required_target_probability,
        "api_latency_sec": args.api_latency_sec,
        "trigger_interval_sec": args.trigger_interval_sec,
        "time_scale_mode": args.time_scale_mode,
        "layouts": summaries,
    }
    physical = load_physical(args.physical_trial)
    if physical:
        output["physical"] = physical
        output["physical_validation"] = physical_validation(summaries, physical)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "casper_trajectory_replay_summary.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if all_rows:
        write_csv(output_dir / "casper_trajectory_replay_rows.csv", all_rows)
    plot(output_dir / "casper_trajectory_replay_comparison.png", summaries)
    if physical:
        plot_validation(output_dir / "casper_trajectory_replay_validation.png", summaries, physical)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    main()
