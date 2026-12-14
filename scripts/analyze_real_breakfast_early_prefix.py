#!/usr/bin/env python3
"""Analyze early intent evidence from natural real-robot breakfast reaches.

The trial clock is anchored to the dashboard's ``early_motion_started`` event,
not to task selection or the final manual End action.  The script reports both
fixed-time and fixed-displacement prefixes so conclusions do not depend on one
operator's movement speed.
"""

import argparse
import csv
import json
import math
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import rosbag


TARGET_NAMES = {"3": "Cheerios", "4": "Froot Loops", "5": "Chocolate"}


def parse_values(text):
    return [float(value) for value in str(text).replace(",", " ").split() if value]


def read_jsonl(path):
    values = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                values.append(json.loads(line))
    return values


def iso_timestamp(value):
    return datetime.fromisoformat(str(value)).timestamp()


def angle_deg(vector):
    if vector is None or float(np.linalg.norm(vector)) <= 1e-12:
        return float("nan")
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def angle_error_deg(first, second):
    if not np.isfinite(first) or not np.isfinite(second):
        return float("nan")
    return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)


def nearest_record(records, stamp):
    if not records:
        return None
    return min(records, key=lambda item: abs(float(item[0]) - float(stamp)))


def parse_bag(path):
    starts = []
    ends = []
    ee = []
    detections = []
    with rosbag.Bag(path) as bag:
        topics = [
            "/user_study/events",
            "/robot/limb/right/endpoint_state",
            "/apriltag_grasp_registry/detections",
        ]
        for topic, msg, stamp in bag.read_messages(topics=topics):
            stamp_sec = stamp.to_sec()
            if topic == "/user_study/events":
                try:
                    event = json.loads(str(msg.data))
                except Exception:
                    continue
                event_name = str(event.get("event") or "").strip()
                if event_name == "early_motion_started":
                    starts.append((stamp_sec, event))
                elif event_name == "end_intent_trial":
                    ends.append(stamp_sec)
            elif topic == "/robot/limb/right/endpoint_state":
                ee.append(
                    (
                        stamp_sec,
                        np.asarray(
                            [msg.pose.position.x, msg.pose.position.y], dtype=np.float64
                        ),
                    )
                )
            else:
                points = {}
                for detection in msg.detections:
                    if not detection.results:
                        continue
                    hypothesis = detection.results[0]
                    points[str(int(hypothesis.id))] = np.asarray(
                        [
                            hypothesis.pose.pose.position.x,
                            hypothesis.pose.pose.position.y,
                        ],
                        dtype=np.float64,
                    )
                detections.append((stamp_sec, points))

    bounds = []
    end_index = 0
    for start_stamp, event in starts:
        while end_index < len(ends) and ends[end_index] <= start_stamp:
            end_index += 1
        if end_index >= len(ends):
            break
        bounds.append((start_stamp, ends[end_index], event))
        end_index += 1
    return bounds, ee, detections


def probability_vector(row):
    raw_probs = list(row.get("probabilities") or [])
    raw_labels = [str(value) for value in list(row.get("candidate_labels") or [])]
    if not raw_labels and len(raw_probs) == 3:
        raw_labels = ["3", "4", "5"]
    return {label: float(prob) for label, prob in zip(raw_labels, raw_probs)}


def probability_state(rows, target_id, stamp):
    available = [row for row in rows if float(row["_stamp"]) <= float(stamp)]
    if not available:
        return None
    row = available[-1]
    distribution = probability_vector(row)
    if target_id not in distribution or not distribution:
        return None
    predicted = max(distribution, key=distribution.get)
    p_true = float(distribution[target_id])
    other = max(
        [value for label, value in distribution.items() if label != target_id],
        default=0.0,
    )
    return {
        "predicted_target_id": predicted,
        "correct": int(predicted == target_id),
        "true_probability": p_true,
        "true_margin": p_true - float(other),
    }


def recompute_fcc(rows, target_id, start, end, threshold, margin_threshold):
    last_stamp = None
    wrong_confident = 0.0
    fcc = None
    for row in rows:
        stamp = float(row["_stamp"])
        if stamp < start or stamp > end:
            continue
        distribution = probability_vector(row)
        if target_id not in distribution or not distribution:
            continue
        predicted = max(distribution, key=distribution.get)
        p_true = float(distribution[target_id])
        ordered = sorted(distribution.values(), reverse=True)
        top_margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
        confident = ordered[0] >= threshold and top_margin >= margin_threshold
        if fcc is None and predicted == target_id and confident:
            fcc = stamp - start
        if last_stamp is not None and predicted != target_id and confident:
            wrong_confident += max(0.0, stamp - last_stamp)
        last_stamp = stamp
    return fcc, wrong_confident


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, prefix_key):
    grouped = {}
    for row in rows:
        grouped.setdefault(row[prefix_key], []).append(row)
    result = []
    for prefix, values in sorted(grouped.items()):
        result.append(
            {
                prefix_key: prefix,
                "n": len(values),
                "accuracy": float(np.mean([value["correct"] for value in values])),
                "mean_true_probability": float(
                    np.mean([value["true_probability"] for value in values])
                ),
                "mean_true_margin": float(
                    np.mean([value["true_margin"] for value in values])
                ),
                "mean_direction_error_deg": float(
                    np.nanmean([value["direction_error_deg"] for value in values])
                ),
            }
        )
    return result


def plot_summary(time_summary, distance_summary, output_dir, condition):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    for ax, rows, key, xlabel in (
        (axes[0], time_summary, "time_prefix_sec", "Time from first input (s)"),
        (axes[1], distance_summary, "distance_prefix_m", "EE displacement (m)"),
    ):
        x = [row[key] for row in rows]
        accuracy = [100.0 * row["accuracy"] for row in rows]
        probability = [100.0 * row["mean_true_probability"] for row in rows]
        ax.plot(x, accuracy, marker="o", linewidth=1.6, label="Top-goal accuracy")
        ax.plot(x, probability, marker="s", linewidth=1.6, label="True-goal probability")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Percent")
        ax.set_ylim(0.0, 105.0)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Natural early-motion intent evidence: {}".format(condition), fontsize=10)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(
            os.path.join(output_dir, "early_prefix_summary.{}".format(extension)),
            dpi=240,
            bbox_inches="tight",
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True)
    parser.add_argument("--trials", required=True)
    parser.add_argument("--probability", required=True)
    parser.add_argument("--condition", default="condition")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--time-prefixes", default="0.5,1.0,2.0")
    parser.add_argument("--distance-prefixes", default="0.03,0.05,0.10")
    parser.add_argument("--confidence-threshold", type=float, default=0.60)
    parser.add_argument("--margin-threshold", type=float, default=0.0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    time_prefixes = parse_values(args.time_prefixes)
    distance_prefixes = parse_values(args.distance_prefixes)
    trial_records = read_jsonl(args.trials)
    probability_rows = read_jsonl(args.probability)
    for row in probability_rows:
        row["_stamp"] = iso_timestamp(row["timestamp"])
    probability_rows.sort(key=lambda row: row["_stamp"])
    bounds, ee_records, detection_records = parse_bag(args.bag)

    count = min(len(bounds), len(trial_records))
    if count == 0:
        raise RuntimeError("No aligned early-motion trials found")
    if len(bounds) != len(trial_records):
        print(
            "warning: event/trial count differs: {} early-motion events, {} trial records".format(
                len(bounds), len(trial_records)
            )
        )

    trial_rows = []
    time_rows = []
    distance_rows = []
    for index in range(count):
        start, end, event = bounds[index]
        trial = trial_records[index]
        target_id = str(
            trial.get("intended_target_id") or event.get("intended_target_id") or ""
        )
        target_name = str(
            trial.get("intended_target_name")
            or event.get("intended_target_name")
            or TARGET_NAMES.get(target_id, target_id)
        )
        ee_trial = [(stamp, point) for stamp, point in ee_records if start <= stamp <= end]
        if not ee_trial:
            continue
        start_point = nearest_record(ee_trial, start)[1]
        candidates_record = nearest_record(detection_records, start)
        candidates = {} if candidates_record is None else candidates_record[1]
        goal_vector = candidates.get(target_id, np.full(2, np.nan)) - start_point
        goal_angle = angle_deg(goal_vector)
        fcc, wrong_confident = recompute_fcc(
            probability_rows,
            target_id,
            start,
            end,
            args.confidence_threshold,
            args.margin_threshold,
        )
        trial_rows.append(
            {
                "condition": args.condition,
                "trial_index": index + 1,
                "trial_id": trial.get("trial_id", ""),
                "intended_target_id": target_id,
                "intended_target_name": target_name,
                "duration_sec": end - start,
                "recomputed_fcc_sec": "" if fcc is None else fcc,
                "wrong_confident_time_sec": wrong_confident,
                "goal_direction_deg": goal_angle,
            }
        )

        for prefix in time_prefixes:
            stamp = min(end, start + prefix)
            state = probability_state(probability_rows, target_id, stamp)
            if state is None:
                continue
            point = nearest_record(ee_trial, stamp)[1]
            motion_angle = angle_deg(point - start_point)
            time_rows.append(
                {
                    "condition": args.condition,
                    "trial_index": index + 1,
                    "intended_target_name": target_name,
                    "time_prefix_sec": prefix,
                    **state,
                    "ee_displacement_m": float(np.linalg.norm(point - start_point)),
                    "motion_direction_deg": motion_angle,
                    "goal_direction_deg": goal_angle,
                    "direction_error_deg": angle_error_deg(motion_angle, goal_angle),
                }
            )

        for prefix in distance_prefixes:
            reached = next(
                (
                    (stamp, point)
                    for stamp, point in ee_trial
                    if float(np.linalg.norm(point - start_point)) >= prefix
                ),
                None,
            )
            if reached is None:
                continue
            stamp, point = reached
            state = probability_state(probability_rows, target_id, stamp)
            if state is None:
                continue
            motion_angle = angle_deg(point - start_point)
            distance_rows.append(
                {
                    "condition": args.condition,
                    "trial_index": index + 1,
                    "intended_target_name": target_name,
                    "distance_prefix_m": prefix,
                    "elapsed_sec": stamp - start,
                    **state,
                    "motion_direction_deg": motion_angle,
                    "goal_direction_deg": goal_angle,
                    "direction_error_deg": angle_error_deg(motion_angle, goal_angle),
                }
            )

    time_summary = summarize(time_rows, "time_prefix_sec")
    distance_summary = summarize(distance_rows, "distance_prefix_m")
    write_csv(os.path.join(args.output_dir, "trial_summary.csv"), trial_rows)
    write_csv(os.path.join(args.output_dir, "time_prefix_metrics.csv"), time_rows)
    write_csv(os.path.join(args.output_dir, "distance_prefix_metrics.csv"), distance_rows)
    write_csv(os.path.join(args.output_dir, "time_prefix_summary.csv"), time_summary)
    write_csv(os.path.join(args.output_dir, "distance_prefix_summary.csv"), distance_summary)
    plot_summary(time_summary, distance_summary, args.output_dir, args.condition)

    print("analyzed {} trials".format(len(trial_rows)))
    for row in time_summary:
        print(
            "time={:.2f}s accuracy={:.3f} p_true={:.3f} margin={:.3f}".format(
                row["time_prefix_sec"],
                row["accuracy"],
                row["mean_true_probability"],
                row["mean_true_margin"],
            )
        )
    print("outputs: {}".format(os.path.abspath(args.output_dir)))


if __name__ == "__main__":
    main()
