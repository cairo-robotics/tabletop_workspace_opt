#!/usr/bin/env python3
"""Audit real-world trial logs for virtual-user simulation readiness."""

import argparse
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np


def read_jsonl(path):
    rows = []
    errors = 0
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except (TypeError, ValueError):
                errors += 1
    return rows, errors


def finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def describe(values):
    values = [value for value in (finite_number(v) for v in values) if value is not None]
    if not values:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    data = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "mean": float(np.mean(data)),
        "median": float(np.median(data)),
        "p10": float(np.percentile(data, 10)),
        "p90": float(np.percentile(data, 90)),
    }


def event_name(event):
    return str(event.get("event") or "").strip().lower()


def stage(event):
    return str(event.get("stage") or "").strip().lower()


def event_latency(events, start_predicate, end_predicate):
    start = None
    for event in sorted(events, key=lambda item: finite_number(item.get("stamp")) or 0.0):
        stamp = finite_number(event.get("stamp"))
        if stamp is None:
            continue
        if start_predicate(event):
            start = stamp
        elif start is not None and end_predicate(event):
            return max(0.0, stamp - start)
    return None


def has_nested_key(value, wanted):
    if isinstance(value, dict):
        return any(str(key).lower() in wanted or has_nested_key(item, wanted)
                   for key, item in value.items())
    if isinstance(value, list):
        return any(has_nested_key(item, wanted) for item in value)
    return False


def trial_row(trial, source):
    events = list(trial.get("events") or [])
    teleop_time = finite_number(trial.get("teleop_time_sec"))
    teleop_distance = finite_number(trial.get("teleop_distance_m"))
    pregrasp_adjustment_sec = event_latency(
        events,
        lambda e: event_name(e) == "auto_complete" and stage(e) == "pregrasp",
        lambda e: event_name(e) == "confirm_accept" and stage(e) == "grasp",
    )
    selection_confirm_sec = event_latency(
        events,
        lambda e: event_name(e) in ("intent_locked", "confirm_prompt"),
        lambda e: event_name(e) == "confirm_accept" and stage(e) in ("", "selection", "pregrasp"),
    )
    return {
        "source": source,
        "trial_id": trial.get("trial_id", ""),
        "session_id": trial.get("session_id", ""),
        "participant_id": trial.get("participant_id", ""),
        "condition_id": trial.get("condition_id", ""),
        "block_id": trial.get("block_id", ""),
        "task_id": trial.get("task_id", ""),
        "step_id": trial.get("step_id", ""),
        "success": bool(trial.get("success")),
        "correct_inference": trial.get("correct_inference", ""),
        "duration_sec": finite_number(trial.get("duration_sec")),
        "teleop_time_sec": teleop_time,
        "active_joystick_time_sec": finite_number(trial.get("active_joystick_time_sec")),
        "joystick_effort": finite_number(trial.get("joystick_effort")),
        "control_command_count": int(trial.get("control_command_count", 0) or 0),
        "teleop_distance_m": teleop_distance,
        "mean_teleop_speed_mps": (
            teleop_distance / teleop_time if teleop_distance is not None and teleop_time and teleop_time > 0 else None
        ),
        "ee_path_length_m": finite_number(trial.get("ee_path_length_m")),
        "time_to_commit_sec": finite_number(trial.get("time_to_commit_sec")),
        "time_to_first_correct_lock_sec": finite_number(trial.get("time_to_first_correct_lock_sec")),
        "first_confirmation_latency_sec": finite_number(trial.get("first_confirmation_latency_sec")),
        "selection_confirm_sec_from_events": selection_confirm_sec,
        "pregrasp_adjustment_sec_from_events": pregrasp_adjustment_sec,
        "confirmation_count": int(trial.get("confirmation_count", 0) or 0),
        "cancel_count": int(trial.get("cancel_count", 0) or 0),
        "auto_stalled_count": int(trial.get("auto_stalled_count", 0) or 0),
        "event_count": len(events),
        "has_raw_joy_axes": has_nested_key(trial, {"axes", "joy_axes", "raw_axes"}),
        "has_raw_joy_buttons": has_nested_key(trial, {"buttons", "joy_buttons", "raw_buttons"}),
    }


def observation_stats(observations):
    states = Counter()
    phases = Counter()
    reasons = Counter()
    trajectory_points = []
    trajectory_durations = []
    trajectory_displacements = []
    image_count = 0
    image_exists = 0
    raw_axes = raw_buttons = 0
    for row in observations:
        states[str(row.get("execution_state") or "<missing>")] += 1
        phases[str(row.get("control_phase") or "<missing>")] += 1
        reasons[str(row.get("save_reason") or "<missing>")] += 1
        summary = row.get("trajectory_summary") or {}
        trajectory_points.append(summary.get("num_points"))
        trajectory_durations.append(summary.get("duration_sec"))
        trajectory_displacements.append(summary.get("displacement_m"))
        image_path = str(row.get("image_path") or "")
        if image_path:
            image_count += 1
            image_exists += int(os.path.exists(image_path))
        raw_axes += int(has_nested_key(row, {"axes", "joy_axes", "raw_axes"}))
        raw_buttons += int(has_nested_key(row, {"buttons", "joy_buttons", "raw_buttons"}))
    return {
        "count": len(observations),
        "execution_states": dict(states),
        "control_phases": dict(phases),
        "save_reasons": dict(reasons),
        "trajectory_points": describe(trajectory_points),
        "trajectory_duration_sec": describe(trajectory_durations),
        "trajectory_displacement_m": describe(trajectory_displacements),
        "image_paths_recorded": image_count,
        "image_paths_existing_now": image_exists,
        "rows_with_raw_joy_axes": raw_axes,
        "rows_with_raw_joy_buttons": raw_buttons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="results/casper_layout_calibration/physical")
    parser.add_argument("--output-dir", default="results/real_trial_audit")
    args = parser.parse_args()

    trial_paths = sorted(glob.glob(os.path.join(args.input_root, "**", "trials.jsonl"), recursive=True))
    observation_paths = sorted(glob.glob(os.path.join(args.input_root, "**", "observations.jsonl"), recursive=True))
    bag_paths = sorted(
        glob.glob(os.path.join(args.input_root, "**", "*.bag"), recursive=True)
        + glob.glob(os.path.join(args.input_root, "**", "*.db3"), recursive=True)
    )
    trial_rows = []
    observations = []
    parse_errors = 0
    event_counts = Counter()
    for path in trial_paths:
        rows, errors = read_jsonl(path)
        parse_errors += errors
        for trial in rows:
            trial_rows.append(trial_row(trial, os.path.relpath(path, args.input_root)))
            event_counts.update(event_name(event) for event in (trial.get("events") or []))
    for path in observation_paths:
        rows, errors = read_jsonl(path)
        parse_errors += errors
        observations.extend(rows)

    metric_names = [
        "duration_sec", "teleop_time_sec", "active_joystick_time_sec", "joystick_effort",
        "teleop_distance_m", "mean_teleop_speed_mps", "ee_path_length_m",
        "time_to_commit_sec", "time_to_first_correct_lock_sec", "first_confirmation_latency_sec",
        "selection_confirm_sec_from_events", "pregrasp_adjustment_sec_from_events",
    ]
    metric_distributions = {
        name: describe(row.get(name) for row in trial_rows) for name in metric_names
    }
    raw_axes_trials = sum(bool(row["has_raw_joy_axes"]) for row in trial_rows)
    raw_button_trials = sum(bool(row["has_raw_joy_buttons"]) for row in trial_rows)
    obs_stats = observation_stats(observations)
    capabilities = {
        "calibrate_timing_and_path_statistics": bool(trial_rows),
        "offline_endpoint_trajectory_replay": any(
            (row.get("trajectory_summary") or {}).get("available") for row in observations
        ),
        "calibrate_pregrasp_confirmation_delay": metric_distributions[
            "pregrasp_adjustment_sec_from_events"
        ]["count"] > 0,
        "exact_raw_joystick_replay": bool(raw_axes_trials or obs_stats["rows_with_raw_joy_axes"]),
        "exact_button_edge_replay": bool(raw_button_trials or obs_stats["rows_with_raw_joy_buttons"]),
        "rosbag_replay": bool(bag_paths),
    }
    limitations = []
    if not capabilities["exact_raw_joystick_replay"]:
        limitations.append("Raw per-sample joystick axes are absent; infer a user policy from EE trajectories and aggregate effort.")
    if not capabilities["exact_button_edge_replay"]:
        limitations.append("Raw button samples are absent; event timestamps provide semantic confirmations but not press/release waveforms.")
    if not capabilities["rosbag_replay"]:
        limitations.append("No rosbag/db3 was found under the audited root.")
    limitations.append(
        "The trial logger's active joystick and teleop aggregates stop after the first auto_start; "
        "they do not isolate joystick effort during pregrasp adjustment."
    )

    report = {
        "schema_version": 1,
        "input_root": os.path.abspath(args.input_root),
        "files": {"trials": trial_paths, "observations": observation_paths, "bags": bag_paths},
        "parse_errors": parse_errors,
        "trial_count": len(trial_rows),
        "successful_trial_count": sum(bool(row["success"]) for row in trial_rows),
        "observation_count": len(observations),
        "event_counts": dict(event_counts),
        "metric_distributions": metric_distributions,
        "observation_summary": obs_stats,
        "capabilities": capabilities,
        "limitations": limitations,
        "recommended_virtual_user_defaults": {
            "active_joystick_time_sec": metric_distributions["active_joystick_time_sec"]["median"],
            "mean_teleop_speed_mps": metric_distributions["mean_teleop_speed_mps"]["median"],
            "time_to_commit_sec": metric_distributions["time_to_commit_sec"]["median"],
            "pregrasp_adjustment_sec": metric_distributions["pregrasp_adjustment_sec_from_events"]["median"],
        },
    }

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "audit.json")
    csv_path = os.path.join(args.output_dir, "trials.csv")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    if trial_rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trial_rows[0]))
            writer.writeheader()
            writer.writerows(trial_rows)
    print(json.dumps({
        "trial_count": report["trial_count"],
        "successful_trial_count": report["successful_trial_count"],
        "observation_count": report["observation_count"],
        "capabilities": capabilities,
        "recommended_virtual_user_defaults": report["recommended_virtual_user_defaults"],
        "report": os.path.abspath(report_path),
        "trials_csv": os.path.abspath(csv_path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
