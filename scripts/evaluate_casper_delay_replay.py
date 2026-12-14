#!/usr/bin/env python3
"""Replay CASPER predictions at their delayed decision-availability times.

This evaluator separates recognition quality from system latency.  A prediction
made from observation t is applied at t + latency, then evaluated against the
ground-truth target and the trial deadline.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import statistics
import sys
from datetime import datetime

import yaml


PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def expand_paths(patterns):
    paths = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(os.path.expanduser(pattern)))
        paths.extend(matches or [os.path.expanduser(pattern)])
    return sorted(dict.fromkeys(paths))


def read_jsonl(paths):
    rows = []
    for path in expand_paths(paths):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_source_path"] = os.path.abspath(path)
                row["_line_no"] = line_no
                rows.append(row)
    return rows


def number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def stamp(value):
    numeric = number(value)
    if numeric is not None:
        return numeric
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    index = int(math.ceil(float(q) * len(values))) - 1
    return values[max(0, min(index, len(values) - 1))]


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def load_label_map(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    output = {}
    for candidate_id, meta in (raw.get("tag_objects") or {}).items():
        if not isinstance(meta, dict):
            continue
        candidate_id = str(candidate_id)
        output[candidate_id] = candidate_id
        for key in ("grasp_complete_label", "object_name"):
            value = str(meta.get(key) or "").strip()
            if value:
                output[value] = candidate_id
    return output


def target_id(trial, label_map):
    values = [
        trial.get("committed_goal_label"),
        trial.get("final_inferred_goal"),
        trial.get("target_completion_label"),
        trial.get("top_goal_candidate_id_at_end"),
    ]
    for value in values:
        text = str(value or "").strip()
        if text in label_map:
            return label_map[text]
        if text.lstrip("-").isdigit():
            return text
    return ""


def load_trials(paths, label_map, step_filter):
    trials = []
    for row in read_jsonl(paths):
        start_sec = number(row.get("start_time_sec"), stamp(row.get("start_time_iso")))
        end_sec = number(row.get("end_time_sec"), stamp(row.get("end_time_iso")))
        step = str(row.get("step_id") or row.get("command") or "").strip()
        if step_filter and step not in step_filter:
            continue
        target = target_id(row, label_map)
        if start_sec is None or end_sec is None or end_sec < start_sec or not target:
            continue
        trials.append(
            {
                "trial_id": str(row.get("trial_id") or "trial_{}".format(len(trials) + 1)),
                "condition_id": str(row.get("condition_id") or ""),
                "step_id": step,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": end_sec - start_sec,
                "target_candidate_id": target,
                "source_path": row["_source_path"],
            }
        )
    return sorted(trials, key=lambda item: item["start_sec"])


def nested(row, key):
    timing = row.get("timing") or {}
    return row.get(key) if row.get(key) is not None else timing.get(key)


def prediction_observation_sec(row):
    explicit = number(nested(row, "observation_snapshot_stamp_sec"))
    if explicit is not None:
        return explicit
    response = stamp(row.get("timestamp"))
    if response is None:
        return None
    age = number(row.get("observation_age_sec"))
    if age is None:
        age = number(row.get("latency_sec_total"), number(row.get("latency_sec_wall"), 0.0))
    return response - max(0.0, age or 0.0)


def prediction_latency(row):
    for key in (
        "latency_sec_observation_to_decision",
        "observation_age_sec",
        "latency_sec_end_to_end",
        "latency_sec_total",
        "latency_sec_wall",
    ):
        value = number(nested(row, key))
        if value is not None:
            return max(0.0, value)
    return 0.0


def load_predictions(paths):
    predictions = []
    dropped = 0
    errors = 0
    confirmations = []
    measured_latencies = []
    for row in read_jsonl(paths):
        record_type = str(row.get("record_type") or "prediction")
        if record_type == "confirmation_event":
            confirmations.append(row)
            continue
        if record_type == "prediction_dropped":
            dropped += 1
            measured_latencies.append(prediction_latency(row))
            continue
        if record_type == "prediction_error":
            errors += 1
            continue
        if record_type != "prediction":
            continue
        observation_sec = prediction_observation_sec(row)
        if observation_sec is None:
            continue
        measured_latencies.append(prediction_latency(row))
        predictions.append(
            {
                "observation_sec": observation_sec,
                "recorded_latency_sec": prediction_latency(row),
                "candidate_id": str(row.get("predicted_candidate_id") or "").strip(),
                "confident": bool(row.get("confident")),
                "pose_drift_m": number(nested(row, "pose_drift_during_inference_m")),
                "source_path": row["_source_path"],
                "line_no": row["_line_no"],
            }
        )
    return predictions, {"dropped": dropped, "errors": errors}, confirmations, measured_latencies


def replay_trial(trial, predictions, latency_fn, required_consecutive, max_age):
    events = []
    for prediction in predictions:
        observation = prediction["observation_sec"]
        if not (trial["start_sec"] <= observation <= trial["end_sec"]):
            continue
        latency = latency_fn(prediction)
        apply_sec = observation + latency
        events.append(dict(prediction, latency_sec=latency, apply_sec=apply_sec))
    events.sort(key=lambda item: (item["apply_sec"], item["line_no"]))

    applied = []
    late = 0
    stale_dropped = 0
    for event in events:
        if event["apply_sec"] > trial["end_sec"]:
            late += 1
            continue
        if max_age > 0.0 and event["latency_sec"] > max_age:
            stale_dropped += 1
            continue
        applied.append(event)

    target = trial["target_candidate_id"]
    confident = [event for event in applied if event["confident"] and event["candidate_id"]]
    wrong = [event for event in confident if event["candidate_id"] != target]
    final_id = confident[-1]["candidate_id"] if confident else ""
    first_correct = next((event for event in confident if event["candidate_id"] == target), None)

    switches = 0
    previous = ""
    consecutive_id = ""
    consecutive_count = 0
    first_commit = None
    first_correct_commit = None
    for event in confident:
        candidate_id = event["candidate_id"]
        if previous and candidate_id != previous:
            switches += 1
        previous = candidate_id
        if candidate_id == consecutive_id:
            consecutive_count += 1
        else:
            consecutive_id = candidate_id
            consecutive_count = 1
        if consecutive_count >= required_consecutive:
            if first_commit is None:
                first_commit = event
            if candidate_id == target and first_correct_commit is None:
                first_correct_commit = event

    ages = [event["latency_sec"] for event in applied]
    drifts = [event["pose_drift_m"] for event in applied if event["pose_drift_m"] is not None]
    output = dict(trial)
    output.update(
        {
            "prediction_count": len(events),
            "applied_prediction_count": len(applied),
            "confident_prediction_count": len(confident),
            "late_prediction_count": late,
            "stale_dropped_count": stale_dropped,
            "wrong_confident_count": len(wrong),
            "false_confident_rate": float(len(wrong)) / len(confident) if confident else None,
            "intent_switch_count": switches,
            "final_predicted_candidate_id": final_id,
            "final_intent_match": bool(final_id and final_id == target),
            "first_correct_confident_sec": (
                first_correct["apply_sec"] - trial["start_sec"] if first_correct else None
            ),
            "first_commit_sec": first_commit["apply_sec"] - trial["start_sec"] if first_commit else None,
            "first_commit_candidate_id": first_commit["candidate_id"] if first_commit else "",
            "first_commit_correct": bool(first_commit and first_commit["candidate_id"] == target),
            "first_correct_commit_sec": (
                first_correct_commit["apply_sec"] - trial["start_sec"] if first_correct_commit else None
            ),
            "mean_observation_age_sec": mean(ages),
            "p95_observation_age_sec": percentile(ages, 0.95),
            "mean_pose_drift_m": mean(drifts),
        }
    )
    return output


def aggregate(rows):
    confident_total = sum(row["confident_prediction_count"] for row in rows)
    wrong_total = sum(row["wrong_confident_count"] for row in rows)
    return {
        "trials": len(rows),
        "final_intent_match_rate": mean([1.0 if row["final_intent_match"] else 0.0 for row in rows]),
        "first_commit_correct_rate": mean([1.0 if row["first_commit_correct"] else 0.0 for row in rows]),
        "false_confident_prediction_rate": (
            float(wrong_total) / confident_total if confident_total else None
        ),
        "wrong_confident_count_per_trial": mean([row["wrong_confident_count"] for row in rows]),
        "intent_switches_per_trial": mean([row["intent_switch_count"] for row in rows]),
        "first_correct_confident_sec_mean": mean([row["first_correct_confident_sec"] for row in rows]),
        "first_correct_commit_sec_mean": mean([row["first_correct_commit_sec"] for row in rows]),
        "observation_age_sec_mean": mean([row["mean_observation_age_sec"] for row in rows]),
        "late_predictions_per_trial": mean([row["late_prediction_count"] for row in rows]),
        "stale_dropped_per_trial": mean([row["stale_dropped_count"] for row in rows]),
    }


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-jsonl", nargs="+", required=True)
    parser.add_argument("--trial-jsonl", nargs="+", required=True)
    parser.add_argument(
        "--object-map",
        default=os.path.join(PACKAGE_ROOT, "config", "apriltag_object_map.yaml"),
    )
    parser.add_argument("--task-step-filter", default="")
    parser.add_argument("--latency-mode", choices=("recorded", "bootstrap", "fixed"), default="recorded")
    parser.add_argument("--latency-source-jsonl", nargs="+", default=[])
    parser.add_argument("--fixed-latency-sec", type=float, default=2.5)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--required-consecutive", type=int, default=1)
    parser.add_argument("--max-observation-age-sec", type=float, default=0.0)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--trial-output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    random_source = random.Random(args.seed)
    label_map = load_label_map(args.object_map)
    step_filter = set(item.strip() for item in args.task_step_filter.split(",") if item.strip())
    trials = load_trials(args.trial_jsonl, label_map, step_filter)
    predictions, online_diagnostics, confirmations, _ = load_predictions(args.prediction_jsonl)
    source_paths = args.latency_source_jsonl or args.prediction_jsonl
    _, _, _, latency_pool = load_predictions(source_paths)
    if not trials:
        raise RuntimeError("no valid ground-truth trials matched the requested filters")
    if not predictions:
        raise RuntimeError("no prediction records found")
    if args.latency_mode == "bootstrap" and not latency_pool:
        raise RuntimeError("bootstrap mode requires at least one measured latency")

    rollout_summaries = []
    all_rows = []
    rollout_count = max(1, int(args.rollouts))
    for rollout in range(rollout_count):
        if args.latency_mode == "recorded":
            latency_fn = lambda item: item["recorded_latency_sec"]
        elif args.latency_mode == "fixed":
            latency_fn = lambda _item: max(0.0, args.fixed_latency_sec)
        else:
            latency_fn = lambda _item: random_source.choice(latency_pool)
        rows = [
            replay_trial(
                trial,
                predictions,
                latency_fn,
                max(1, args.required_consecutive),
                max(0.0, args.max_observation_age_sec),
            )
            for trial in trials
        ]
        for row in rows:
            row["rollout"] = rollout
        all_rows.extend(rows)
        rollout_summaries.append(aggregate(rows))

    keys = rollout_summaries[0].keys()
    aggregate_across_rollouts = {
        key: mean([number(item.get(key)) for item in rollout_summaries]) for key in keys
    }
    confirmation_latencies = [
        number(row.get("latency_sec_prediction_to_confirmation")) for row in confirmations
    ]
    summary = {
        "version": "casper_delay_replay_v1",
        "latency_mode": args.latency_mode,
        "rollouts": rollout_count,
        "required_consecutive": max(1, args.required_consecutive),
        "max_observation_age_sec": max(0.0, args.max_observation_age_sec),
        "prediction_records": len(predictions),
        "online_dropped_prediction_records": online_diagnostics["dropped"],
        "online_prediction_error_records": online_diagnostics["errors"],
        "confirmation_records": len(confirmations),
        "confirmation_latency_sec_mean": mean(confirmation_latencies),
        "measured_latency_sec": {
            "mean": mean(latency_pool),
            "median": statistics.median(latency_pool) if latency_pool else None,
            "p95": percentile(latency_pool, 0.95),
            "max": max(latency_pool) if latency_pool else None,
        },
        "metrics": aggregate_across_rollouts,
        "rollout_metrics": rollout_summaries,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    write_csv(args.trial_output, all_rows)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
