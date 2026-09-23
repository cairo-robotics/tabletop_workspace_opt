#!/usr/bin/env python3
"""Export user study trial logs to a block-level analysis CSV."""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
import yaml


DEFAULT_COLUMNS = [
    "session_id",
    "participant_id",
    "condition_id",
    "layout_condition",
    "block_id",
    "condition_order",
    "task_type",
    "target_selection_source",
    "destination_inference_mode",
    "autonomy_mode",
    "n_trials",
    "n_pickup_trials",
    "n_destination_trials",
    "n_interrupted_after_commit",
    "n_interrupted_during_execution",
    "n_failed_after_commit",
    "n_failed_without_commit",
    "success_rate_all",
    "success_rate_pickup",
    "success_rate_destination",
    "ik_safety_reject_trial_count",
    "ik_safety_reject_trial_rate",
    "mean_ik_safety_reject_count",
    "destination_correct_inference_rate",
    "mean_duration_sec",
    "mean_duration_pickup_sec",
    "mean_duration_destination_sec",
    "mean_time_to_commit_sec",
    "mean_time_to_commit_pickup_sec",
    "mean_time_to_commit_destination_sec",
    "mean_autonomous_time_sec",
    "mean_autonomous_time_pickup_sec",
    "mean_autonomous_time_destination_sec",
    "mean_teleop_time_sec",
    "mean_teleop_time_pickup_sec",
    "mean_teleop_time_destination_sec",
    "mean_teleop_distance_proportion",
    "mean_teleop_distance_proportion_pickup",
    "mean_teleop_distance_proportion_destination",
    "mean_autonomous_distance_proportion",
    "mean_autonomous_distance_proportion_pickup",
    "mean_autonomous_distance_proportion_destination",
    "mean_avg_teleop_entropy",
    "mean_avg_teleop_entropy_pickup",
    "mean_avg_teleop_entropy_destination",
    "mean_confirmation_count",
    "mean_top_goal_switch_count",
    "mean_distribution_snapshot_count",
    "mean_casper_prediction_count",
    "mean_casper_confident_count",
    "mean_casper_self_consistency_confident_count",
    "mean_casper_temporal_gate_blocked_count",
    "mean_casper_temporal_stable_count",
    "mean_casper_intent_switch_count",
    "mean_casper_mean_latency_sec",
    "mean_casper_agreement_with_top_goal_rate",
    "casper_final_target_match_rate",
    "mean_casper_first_target_prediction_sec",
    "mean_casper_first_confident_target_prediction_sec",
    "mean_casper_first_stable_target_prediction_sec",
    "mean_casper_wrong_confident_count",
    "mean_casper_wrong_confident_rate",
    "mean_promptdp_prediction_count",
    "mean_promptdp_confident_count",
    "mean_promptdp_intent_switch_count",
    "mean_promptdp_mean_latency_sec",
    "mean_promptdp_agreement_with_top_goal_rate",
    "promptdp_final_target_match_rate",
    "mean_promptdp_first_confident_target_prediction_sec",
    "mean_promptdp_wrong_confident_count",
    "mean_promptdp_wrong_confident_rate",
    "promptdp_precommit_final_target_match_rate",
    "mean_promptdp_precommit_prediction_count",
    "mean_promptdp_precommit_confident_count",
    "mean_promptdp_precommit_intent_switch_count",
    "mean_promptdp_precommit_distinct_intents",
    "mean_promptdp_precommit_first_target_prediction_sec",
    "mean_promptdp_precommit_first_confident_prediction_sec",
    "mean_promptdp_precommit_first_confident_target_prediction_sec",
    "mean_promptdp_precommit_first_stable_target_prediction_sec",
    "mean_promptdp_precommit_wrong_confident_count",
    "mean_promptdp_precommit_wrong_confident_rate",
    "pomdp_precommit_final_target_match_rate",
    "mean_pomdp_precommit_prediction_count",
    "mean_pomdp_precommit_confident_count",
    "mean_pomdp_precommit_intent_switch_count",
    "mean_pomdp_precommit_distinct_intents",
    "mean_pomdp_precommit_first_target_prediction_sec",
    "mean_pomdp_precommit_first_confident_prediction_sec",
    "mean_pomdp_precommit_first_confident_target_prediction_sec",
    "mean_pomdp_precommit_first_stable_target_prediction_sec",
    "mean_pomdp_precommit_wrong_confident_count",
    "mean_pomdp_precommit_wrong_confident_rate",
    "mean_top_goal_first_target_sec",
    "mean_top_goal_first_stable_target_sec",
    "mean_top_goal_wrong_switch_count",
    "mean_cancel_count",
    "mean_timeout_count",
]


def _default_object_map_path():
    return os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        "config",
        "apriltag_object_map.yaml",
    )


def _load_label_to_candidate_id(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    entries = data.get("tag_objects") or data.get("candidate_objects") or {}
    mapping = {}
    for tag_id, meta in entries.items():
        if not isinstance(meta, dict):
            continue
        label = str(meta.get("grasp_complete_label") or "").strip()
        if label:
            mapping[label] = str(tag_id).strip()
    return mapping


def _latest_trial_log(log_dir):
    candidates = sorted(glob.glob(os.path.join(log_dir, "user_study_trials_*.jsonl")))
    return candidates[-1] if candidates else ""


def _default_output_path(input_path):
    root, _ = os.path.splitext(input_path)
    return root + "_block_analysis.csv"


def _load_trials(path):
    trials = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except Exception as exc:
                raise ValueError("line {} is not valid json: {}".format(line_no, exc))
            payload["_line_no"] = line_no
            trials.append(payload)
    return trials


def _step_role(step_id):
    value = str(step_id or "").strip().lower()
    if "destination" in value or value.startswith("place_"):
        return "destination"
    if (
        "brick" in value
        or "pick" in value
        or "object" in value
        or value.startswith("select_")
        or "item" in value
    ):
        return "pickup"
    return "other"


def _trial_has_meaningful_activity(trial):
    if bool(trial.get("success")):
        return True
    if int(trial.get("confirmation_count", 0) or 0) > 0:
        return True
    if int(trial.get("cancel_count", 0) or 0) > 0:
        return True
    if int(trial.get("timeout_count", 0) or 0) > 0:
        return True
    if int(trial.get("intent_locked_count", 0) or 0) > 0:
        return True
    if int(trial.get("auto_stalled_count", 0) or 0) > 0:
        return True
    if float(trial.get("autonomous_time_sec", 0.0) or 0.0) > 0.0:
        return True
    if trial.get("time_to_commit_sec") is not None:
        return True
    events = list(trial.get("events") or [])
    meaningful_events = {
        "confirm_prompt",
        "confirm_accept",
        "confirm_cancel",
        "confirm_timeout",
        "auto_start",
        "auto_complete",
        "auto_stalled",
        "grasp_complete",
        "release_complete",
        "manual_advance",
        "quick_rescan",
        "send_home",
    }
    for event in events:
        if str(event.get("event") or "").strip() in meaningful_events:
            return True
    return False


def _include_in_analysis(trial):
    failure_reason = str(trial.get("failure_reason") or "").strip()
    if failure_reason == "node_shutdown" and not _trial_has_meaningful_activity(trial):
        return False
    return True


def _analysis_outcome(trial):
    if bool(trial.get("success")):
        return "success"
    failure_reason = str(trial.get("failure_reason") or "").strip()
    committed = trial.get("time_to_commit_sec") is not None
    if failure_reason == "node_shutdown":
        if _trial_has_meaningful_activity(trial):
            if committed:
                return "interrupted_after_commit"
            return "interrupted_during_execution"
        return "aborted_inactive"
    if committed:
        return "failed_after_commit"
    return "failed_without_commit"


def _safe_mean(values):
    if not values:
        return ""
    return sum(values) / float(len(values))


def _safe_rate(numerator, denominator):
    if denominator <= 0:
        return ""
    return float(numerator) / float(denominator)


def _float_or_none(value, default=None):
    try:
        if value in (None, ""):
            return default
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return 1.0 if value.strip().lower() == "true" else 0.0
        return float(value)
    except Exception:
        return default


def _stringify(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _unique_or_mixed(values):
    cleaned = [str(v).strip() for v in values if str(v).strip()]
    if not cleaned:
        return ""
    unique = []
    for value in cleaned:
        if value not in unique:
            unique.append(value)
    if len(unique) == 1:
        return unique[0]
    return "mixed"


def _as_list(value):
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    return [value]


def _first_time(items, predicate):
    times = []
    for item in items:
        if not isinstance(item, dict) or not predicate(item):
            continue
        try:
            times.append(float(item.get("t_rel_sec")))
        except Exception:
            continue
    return None if not times else min(times)


def _first_stable_time(items, predicate, min_count=2):
    streak = 0
    first_time = None
    for item in sorted(
        [entry for entry in items if isinstance(entry, dict)],
        key=lambda entry: float(entry.get("t_rel_sec", 0.0) or 0.0),
    ):
        if predicate(item):
            if streak == 0:
                try:
                    first_time = float(item.get("t_rel_sec"))
                except Exception:
                    first_time = None
            streak += 1
            if streak >= min_count:
                return first_time
        else:
            streak = 0
            first_time = None
    return None


def _prediction_time(item):
    return _float_or_none(item.get("t_rel_sec"), default=1e12)


def _sorted_predictions(items):
    return sorted(
        [item for item in items if isinstance(item, dict)],
        key=lambda item: _prediction_time(item),
    )


def _predicted_id(item):
    return str(item.get("predicted_candidate_id") or item.get("intent_id") or "").strip()


def _precommit_predictions(predictions, commit_sec):
    if commit_sec is None:
        return _sorted_predictions(predictions)
    return [
        item
        for item in _sorted_predictions(predictions)
        if _prediction_time(item) <= float(commit_sec)
    ]


def _latest_prediction(items):
    rows = _sorted_predictions(items)
    return rows[-1] if rows else {}


def _intent_switch_count(items):
    count = 0
    previous = ""
    for item in _sorted_predictions(items):
        current = _predicted_id(item)
        if not current:
            continue
        if previous and current != previous:
            count += 1
        previous = current
    return count


def _distinct_intents(items):
    values = []
    for item in _sorted_predictions(items):
        current = _predicted_id(item)
        if current and current not in values:
            values.append(current)
    return values


def _advisor_derived_metrics(prefix, predictions, latest, target_set, commit_sec):
    confident = [item for item in predictions if bool(item.get("confident"))]
    wrong_confident = [
        item
        for item in confident
        if target_set and _predicted_id(item) not in target_set
    ]
    precommit = _precommit_predictions(predictions, commit_sec)
    precommit_confident = [item for item in precommit if bool(item.get("confident"))]
    precommit_latest = _latest_prediction(precommit)
    precommit_latest_id = _predicted_id(precommit_latest)
    precommit_wrong_confident = [
        item
        for item in precommit_confident
        if target_set and _predicted_id(item) not in target_set
    ]
    return {
        "{}_final_matches_target".format(prefix): bool(target_set and latest in target_set),
        "{}_first_confident_target_prediction_sec".format(prefix): _first_time(
            confident,
            lambda item: _predicted_id(item) in target_set,
        ),
        "{}_wrong_confident_count".format(prefix): len(wrong_confident),
        "{}_wrong_confident_rate".format(prefix): (
            float(len(wrong_confident)) / float(len(confident)) if confident else None
        ),
        "{}_precommit_prediction_count".format(prefix): len(precommit),
        "{}_precommit_confident_count".format(prefix): len(precommit_confident),
        "{}_precommit_final_matches_target".format(prefix): bool(target_set and precommit_latest_id in target_set),
        "{}_precommit_intent_switch_count".format(prefix): _intent_switch_count(precommit),
        "{}_precommit_distinct_intents".format(prefix): len(_distinct_intents(precommit)),
        "{}_precommit_first_target_prediction_sec".format(prefix): _first_time(
            precommit,
            lambda item: _predicted_id(item) in target_set,
        ),
        "{}_precommit_first_confident_prediction_sec".format(prefix): _first_time(
            precommit_confident,
            lambda _item: True,
        ),
        "{}_precommit_first_confident_target_prediction_sec".format(prefix): _first_time(
            precommit_confident,
            lambda item: _predicted_id(item) in target_set,
        ),
        "{}_precommit_first_stable_target_prediction_sec".format(prefix): _first_stable_time(
            precommit_confident,
            lambda item: _predicted_id(item) in target_set,
            min_count=2,
        ),
        "{}_precommit_wrong_confident_count".format(prefix): len(precommit_wrong_confident),
        "{}_precommit_wrong_confident_rate".format(prefix): (
            float(len(precommit_wrong_confident)) / float(len(precommit_confident))
            if precommit_confident
            else None
        ),
    }


def _target_candidate_ids(trial, label_to_candidate_id):
    labels = []
    final_goal = str(trial.get("final_inferred_goal") or "").strip()
    if final_goal:
        labels.append(final_goal)
    else:
        labels.extend(str(item).strip() for item in _as_list(trial.get("target_completion_labels")) if str(item).strip())
        target_label = str(trial.get("target_completion_label") or "").strip()
        if target_label:
            labels.append(target_label)
    ids = []
    for label in labels:
        candidate_id = label_to_candidate_id.get(label, "")
        if candidate_id and candidate_id not in ids:
            ids.append(candidate_id)
    return ids


def _derived_trial_metrics(trial, label_to_candidate_id):
    target_set = set(_target_candidate_ids(trial, label_to_candidate_id))
    casper_predictions = [item for item in _as_list(trial.get("casper_predictions")) if isinstance(item, dict)]
    promptdp_predictions = [item for item in _as_list(trial.get("promptdp_predictions")) if isinstance(item, dict)]
    intent_timeline = [item for item in _as_list(trial.get("intent_timeline")) if isinstance(item, dict)]
    confident = [item for item in casper_predictions if bool(item.get("confident"))]
    wrong_confident = [
        item
        for item in confident
        if target_set and str(item.get("predicted_candidate_id") or "").strip() not in target_set
    ]
    latest = str(trial.get("casper_latest_candidate_id") or "").strip()
    commit_sec = _float_or_none(trial.get("time_to_commit_sec"))
    metrics = {
        "casper_final_matches_target": bool(target_set and latest in target_set),
        "casper_first_target_prediction_sec": _first_time(
            casper_predictions,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
        ),
        "casper_first_confident_target_prediction_sec": _first_time(
            confident,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
        ),
        "casper_first_stable_target_prediction_sec": _first_stable_time(
            confident,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
            min_count=2,
        ),
        "casper_wrong_confident_count": len(wrong_confident),
        "casper_wrong_confident_rate": (
            float(len(wrong_confident)) / float(len(confident)) if confident else None
        ),
        "top_goal_first_target_sec": _first_time(
            intent_timeline,
            lambda item: str(item.get("top_goal_candidate_id") or "").strip() in target_set,
        ),
        "top_goal_first_stable_target_sec": _first_stable_time(
            intent_timeline,
            lambda item: str(item.get("top_goal_candidate_id") or "").strip() in target_set,
            min_count=2,
        ),
        "top_goal_wrong_switch_count": sum(
            1
            for item in intent_timeline
            if str(item.get("event") or "").strip() == "top_goal_switch"
            and target_set
            and str(item.get("top_goal_candidate_id") or "").strip() not in target_set
        ),
    }
    metrics.update(
        _advisor_derived_metrics(
            "promptdp",
            promptdp_predictions,
            str(trial.get("promptdp_latest_candidate_id") or "").strip(),
            target_set,
            commit_sec,
        )
    )
    pomdp_aliases = {}
    for key, value in metrics.items():
        if key.startswith("promptdp_precommit_"):
            pomdp_aliases["pomdp_" + key[len("promptdp_"):]] = value
    metrics.update(pomdp_aliases)
    return metrics


def _group_key(trial):
    return (
        str(trial.get("session_id") or "").strip(),
        str(trial.get("participant_id") or "").strip(),
        str(trial.get("condition_id") or "").strip(),
        str(trial.get("task_id") or "").strip(),
    )


def _build_block_row(trials, autonomy_mode, label_to_candidate_id):
    pickup_trials = [trial for trial in trials if _step_role(trial.get("step_id")) == "pickup"]
    destination_trials = [trial for trial in trials if _step_role(trial.get("step_id")) == "destination"]
    outcomes = [_analysis_outcome(trial) for trial in trials]

    all_duration = [_float_or_none(trial.get("duration_sec")) for trial in trials]
    pickup_duration = [_float_or_none(trial.get("duration_sec")) for trial in pickup_trials]
    destination_duration = [_float_or_none(trial.get("duration_sec")) for trial in destination_trials]

    all_commit = [_float_or_none(trial.get("time_to_commit_sec")) for trial in trials]
    pickup_commit = [_float_or_none(trial.get("time_to_commit_sec")) for trial in pickup_trials]
    destination_commit = [_float_or_none(trial.get("time_to_commit_sec")) for trial in destination_trials]

    auto_time = [_float_or_none(trial.get("autonomous_time_sec")) for trial in trials]
    pickup_auto_time = [_float_or_none(trial.get("autonomous_time_sec")) for trial in pickup_trials]
    destination_auto_time = [_float_or_none(trial.get("autonomous_time_sec")) for trial in destination_trials]
    teleop_time = [_float_or_none(trial.get("teleop_time_sec")) for trial in trials]
    pickup_teleop_time = [_float_or_none(trial.get("teleop_time_sec")) for trial in pickup_trials]
    destination_teleop_time = [_float_or_none(trial.get("teleop_time_sec")) for trial in destination_trials]
    teleop_distance_prop = [_float_or_none(trial.get("teleop_distance_proportion")) for trial in trials]
    pickup_teleop_distance_prop = [_float_or_none(trial.get("teleop_distance_proportion")) for trial in pickup_trials]
    destination_teleop_distance_prop = [_float_or_none(trial.get("teleop_distance_proportion")) for trial in destination_trials]
    autonomous_distance_prop = []
    pickup_autonomous_distance_prop = []
    destination_autonomous_distance_prop = []
    for trial in trials:
        value = _float_or_none(trial.get("teleop_distance_proportion"))
        autonomous_distance_prop.append(None if value is None else max(0.0, 1.0 - value))
    for trial in pickup_trials:
        value = _float_or_none(trial.get("teleop_distance_proportion"))
        pickup_autonomous_distance_prop.append(None if value is None else max(0.0, 1.0 - value))
    for trial in destination_trials:
        value = _float_or_none(trial.get("teleop_distance_proportion"))
        destination_autonomous_distance_prop.append(None if value is None else max(0.0, 1.0 - value))
    avg_teleop_entropy = [_float_or_none(trial.get("avg_teleop_entropy")) for trial in trials]
    pickup_avg_teleop_entropy = [_float_or_none(trial.get("avg_teleop_entropy")) for trial in pickup_trials]
    destination_avg_teleop_entropy = [_float_or_none(trial.get("avg_teleop_entropy")) for trial in destination_trials]
    confirmations = [_float_or_none(trial.get("confirmation_count")) for trial in trials]
    ik_safety_reject_counts = [
        _float_or_none(trial.get("ik_safety_reject_count")) for trial in trials
    ]
    switches = [_float_or_none(trial.get("top_goal_switch_count")) for trial in trials]
    distribution_snapshot_counts = [_float_or_none(trial.get("distribution_snapshot_count")) for trial in trials]
    casper_prediction_counts = [_float_or_none(trial.get("casper_prediction_count")) for trial in trials]
    casper_confident_counts = [_float_or_none(trial.get("casper_confident_count")) for trial in trials]
    casper_self_consistency_confident_counts = [
        _float_or_none(trial.get("casper_self_consistency_confident_count")) for trial in trials
    ]
    casper_temporal_gate_blocked_counts = [
        _float_or_none(trial.get("casper_temporal_gate_blocked_count")) for trial in trials
    ]
    casper_temporal_stable_counts = [
        _float_or_none(trial.get("casper_temporal_stable_count")) for trial in trials
    ]
    casper_switches = [_float_or_none(trial.get("casper_intent_switch_count")) for trial in trials]
    casper_latencies = [_float_or_none(trial.get("casper_mean_latency_sec")) for trial in trials]
    casper_agreement_rates = [_float_or_none(trial.get("casper_agreement_with_top_goal_rate")) for trial in trials]
    promptdp_prediction_counts = [_float_or_none(trial.get("promptdp_prediction_count")) for trial in trials]
    promptdp_confident_counts = [_float_or_none(trial.get("promptdp_confident_count")) for trial in trials]
    promptdp_switches = [_float_or_none(trial.get("promptdp_intent_switch_count")) for trial in trials]
    promptdp_latencies = [_float_or_none(trial.get("promptdp_mean_latency_sec")) for trial in trials]
    promptdp_agreement_rates = [_float_or_none(trial.get("promptdp_agreement_with_top_goal_rate")) for trial in trials]
    derived = [_derived_trial_metrics(trial, label_to_candidate_id) for trial in trials]
    casper_target_matches = [1.0 if item["casper_final_matches_target"] else 0.0 for item in derived]
    casper_first_target = [item["casper_first_target_prediction_sec"] for item in derived]
    casper_first_confident_target = [item["casper_first_confident_target_prediction_sec"] for item in derived]
    casper_first_stable_target = [item["casper_first_stable_target_prediction_sec"] for item in derived]
    casper_wrong_confident_counts = [float(item["casper_wrong_confident_count"]) for item in derived]
    casper_wrong_confident_rates = [item["casper_wrong_confident_rate"] for item in derived]
    promptdp_target_matches = [1.0 if item["promptdp_final_matches_target"] else 0.0 for item in derived]
    promptdp_first_confident_target = [
        item["promptdp_first_confident_target_prediction_sec"] for item in derived
    ]
    promptdp_wrong_confident_counts = [float(item["promptdp_wrong_confident_count"]) for item in derived]
    promptdp_wrong_confident_rates = [item["promptdp_wrong_confident_rate"] for item in derived]
    promptdp_precommit_target_matches = [
        1.0 if item["promptdp_precommit_final_matches_target"] else 0.0 for item in derived
    ]
    promptdp_precommit_prediction_counts = [
        float(item["promptdp_precommit_prediction_count"]) for item in derived
    ]
    promptdp_precommit_confident_counts = [
        float(item["promptdp_precommit_confident_count"]) for item in derived
    ]
    promptdp_precommit_switches = [
        float(item["promptdp_precommit_intent_switch_count"]) for item in derived
    ]
    promptdp_precommit_distinct_intents = [
        float(item["promptdp_precommit_distinct_intents"]) for item in derived
    ]
    promptdp_precommit_first_target = [
        item["promptdp_precommit_first_target_prediction_sec"] for item in derived
    ]
    promptdp_precommit_first_confident = [
        item["promptdp_precommit_first_confident_prediction_sec"] for item in derived
    ]
    promptdp_precommit_first_confident_target = [
        item["promptdp_precommit_first_confident_target_prediction_sec"] for item in derived
    ]
    promptdp_precommit_first_stable_target = [
        item["promptdp_precommit_first_stable_target_prediction_sec"] for item in derived
    ]
    promptdp_precommit_wrong_confident_counts = [
        float(item["promptdp_precommit_wrong_confident_count"]) for item in derived
    ]
    promptdp_precommit_wrong_confident_rates = [
        item["promptdp_precommit_wrong_confident_rate"] for item in derived
    ]
    top_goal_first_target = [item["top_goal_first_target_sec"] for item in derived]
    top_goal_first_stable_target = [item["top_goal_first_stable_target_sec"] for item in derived]
    top_goal_wrong_switches = [float(item["top_goal_wrong_switch_count"]) for item in derived]
    cancels = [_float_or_none(trial.get("cancel_count")) for trial in trials]
    timeouts = [_float_or_none(trial.get("timeout_count")) for trial in trials]

    def present(values):
        return [value for value in values if value is not None]

    row = {
        "session_id": str(trials[0].get("session_id") or "").strip(),
        "participant_id": str(trials[0].get("participant_id") or "").strip(),
        "condition_id": str(trials[0].get("condition_id") or "").strip(),
        "layout_condition": _unique_or_mixed(trial.get("layout_condition") for trial in trials),
        "block_id": str(trials[0].get("block_id") or "").strip(),
        "condition_order": "",
        "task_type": _unique_or_mixed(trial.get("task_id") for trial in trials),
        "target_selection_source": _unique_or_mixed(trial.get("target_source") for trial in pickup_trials),
        "destination_inference_mode": _unique_or_mixed(trial.get("target_source") for trial in destination_trials),
        "autonomy_mode": autonomy_mode,
        "n_trials": len(trials),
        "n_pickup_trials": len(pickup_trials),
        "n_destination_trials": len(destination_trials),
        "n_interrupted_after_commit": sum(1 for outcome in outcomes if outcome == "interrupted_after_commit"),
        "n_interrupted_during_execution": sum(
            1 for outcome in outcomes if outcome == "interrupted_during_execution"
        ),
        "n_failed_after_commit": sum(1 for outcome in outcomes if outcome == "failed_after_commit"),
        "n_failed_without_commit": sum(1 for outcome in outcomes if outcome == "failed_without_commit"),
        "success_rate_all": _safe_rate(sum(1 for trial in trials if bool(trial.get("success"))), len(trials)),
        "success_rate_pickup": _safe_rate(
            sum(1 for trial in pickup_trials if bool(trial.get("success"))), len(pickup_trials)
        ),
        "success_rate_destination": _safe_rate(
            sum(1 for trial in destination_trials if bool(trial.get("success"))), len(destination_trials)
        ),
        "ik_safety_reject_trial_count": sum(
            1 for value in ik_safety_reject_counts if value is not None and value > 0
        ),
        "ik_safety_reject_trial_rate": _safe_rate(
            sum(1 for value in ik_safety_reject_counts if value is not None and value > 0),
            len(trials),
        ),
        "mean_ik_safety_reject_count": _safe_mean(present(ik_safety_reject_counts)),
        "destination_correct_inference_rate": _safe_rate(
            sum(1 for trial in destination_trials if bool(trial.get("correct_inference"))),
            len(destination_trials),
        ),
        "mean_duration_sec": _safe_mean(present(all_duration)),
        "mean_duration_pickup_sec": _safe_mean(present(pickup_duration)),
        "mean_duration_destination_sec": _safe_mean(present(destination_duration)),
        "mean_time_to_commit_sec": _safe_mean(present(all_commit)),
        "mean_time_to_commit_pickup_sec": _safe_mean(present(pickup_commit)),
        "mean_time_to_commit_destination_sec": _safe_mean(present(destination_commit)),
        "mean_autonomous_time_sec": _safe_mean(present(auto_time)),
        "mean_autonomous_time_pickup_sec": _safe_mean(present(pickup_auto_time)),
        "mean_autonomous_time_destination_sec": _safe_mean(present(destination_auto_time)),
        "mean_teleop_time_sec": _safe_mean(present(teleop_time)),
        "mean_teleop_time_pickup_sec": _safe_mean(present(pickup_teleop_time)),
        "mean_teleop_time_destination_sec": _safe_mean(present(destination_teleop_time)),
        "mean_teleop_distance_proportion": _safe_mean(present(teleop_distance_prop)),
        "mean_teleop_distance_proportion_pickup": _safe_mean(present(pickup_teleop_distance_prop)),
        "mean_teleop_distance_proportion_destination": _safe_mean(present(destination_teleop_distance_prop)),
        "mean_autonomous_distance_proportion": _safe_mean(present(autonomous_distance_prop)),
        "mean_autonomous_distance_proportion_pickup": _safe_mean(present(pickup_autonomous_distance_prop)),
        "mean_autonomous_distance_proportion_destination": _safe_mean(present(destination_autonomous_distance_prop)),
        "mean_avg_teleop_entropy": _safe_mean(present(avg_teleop_entropy)),
        "mean_avg_teleop_entropy_pickup": _safe_mean(present(pickup_avg_teleop_entropy)),
        "mean_avg_teleop_entropy_destination": _safe_mean(present(destination_avg_teleop_entropy)),
        "mean_confirmation_count": _safe_mean(present(confirmations)),
        "mean_top_goal_switch_count": _safe_mean(present(switches)),
        "mean_distribution_snapshot_count": _safe_mean(present(distribution_snapshot_counts)),
        "mean_casper_prediction_count": _safe_mean(present(casper_prediction_counts)),
        "mean_casper_confident_count": _safe_mean(present(casper_confident_counts)),
        "mean_casper_self_consistency_confident_count": _safe_mean(present(casper_self_consistency_confident_counts)),
        "mean_casper_temporal_gate_blocked_count": _safe_mean(present(casper_temporal_gate_blocked_counts)),
        "mean_casper_temporal_stable_count": _safe_mean(present(casper_temporal_stable_counts)),
        "mean_casper_intent_switch_count": _safe_mean(present(casper_switches)),
        "mean_casper_mean_latency_sec": _safe_mean(present(casper_latencies)),
        "mean_casper_agreement_with_top_goal_rate": _safe_mean(present(casper_agreement_rates)),
        "casper_final_target_match_rate": _safe_mean(casper_target_matches),
        "mean_casper_first_target_prediction_sec": _safe_mean(present(casper_first_target)),
        "mean_casper_first_confident_target_prediction_sec": _safe_mean(present(casper_first_confident_target)),
        "mean_casper_first_stable_target_prediction_sec": _safe_mean(present(casper_first_stable_target)),
        "mean_casper_wrong_confident_count": _safe_mean(present(casper_wrong_confident_counts)),
        "mean_casper_wrong_confident_rate": _safe_mean(present(casper_wrong_confident_rates)),
        "mean_promptdp_prediction_count": _safe_mean(present(promptdp_prediction_counts)),
        "mean_promptdp_confident_count": _safe_mean(present(promptdp_confident_counts)),
        "mean_promptdp_intent_switch_count": _safe_mean(present(promptdp_switches)),
        "mean_promptdp_mean_latency_sec": _safe_mean(present(promptdp_latencies)),
        "mean_promptdp_agreement_with_top_goal_rate": _safe_mean(present(promptdp_agreement_rates)),
        "promptdp_final_target_match_rate": _safe_mean(promptdp_target_matches),
        "mean_promptdp_first_confident_target_prediction_sec": _safe_mean(
            present(promptdp_first_confident_target)
        ),
        "mean_promptdp_wrong_confident_count": _safe_mean(present(promptdp_wrong_confident_counts)),
        "mean_promptdp_wrong_confident_rate": _safe_mean(present(promptdp_wrong_confident_rates)),
        "promptdp_precommit_final_target_match_rate": _safe_mean(promptdp_precommit_target_matches),
        "mean_promptdp_precommit_prediction_count": _safe_mean(present(promptdp_precommit_prediction_counts)),
        "mean_promptdp_precommit_confident_count": _safe_mean(present(promptdp_precommit_confident_counts)),
        "mean_promptdp_precommit_intent_switch_count": _safe_mean(present(promptdp_precommit_switches)),
        "mean_promptdp_precommit_distinct_intents": _safe_mean(present(promptdp_precommit_distinct_intents)),
        "mean_promptdp_precommit_first_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_target)
        ),
        "mean_promptdp_precommit_first_confident_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_confident)
        ),
        "mean_promptdp_precommit_first_confident_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_confident_target)
        ),
        "mean_promptdp_precommit_first_stable_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_stable_target)
        ),
        "mean_promptdp_precommit_wrong_confident_count": _safe_mean(
            present(promptdp_precommit_wrong_confident_counts)
        ),
        "mean_promptdp_precommit_wrong_confident_rate": _safe_mean(
            present(promptdp_precommit_wrong_confident_rates)
        ),
        "pomdp_precommit_final_target_match_rate": _safe_mean(promptdp_precommit_target_matches),
        "mean_pomdp_precommit_prediction_count": _safe_mean(present(promptdp_precommit_prediction_counts)),
        "mean_pomdp_precommit_confident_count": _safe_mean(present(promptdp_precommit_confident_counts)),
        "mean_pomdp_precommit_intent_switch_count": _safe_mean(present(promptdp_precommit_switches)),
        "mean_pomdp_precommit_distinct_intents": _safe_mean(present(promptdp_precommit_distinct_intents)),
        "mean_pomdp_precommit_first_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_target)
        ),
        "mean_pomdp_precommit_first_confident_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_confident)
        ),
        "mean_pomdp_precommit_first_confident_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_confident_target)
        ),
        "mean_pomdp_precommit_first_stable_target_prediction_sec": _safe_mean(
            present(promptdp_precommit_first_stable_target)
        ),
        "mean_pomdp_precommit_wrong_confident_count": _safe_mean(
            present(promptdp_precommit_wrong_confident_counts)
        ),
        "mean_pomdp_precommit_wrong_confident_rate": _safe_mean(
            present(promptdp_precommit_wrong_confident_rates)
        ),
        "mean_top_goal_first_target_sec": _safe_mean(present(top_goal_first_target)),
        "mean_top_goal_first_stable_target_sec": _safe_mean(present(top_goal_first_stable_target)),
        "mean_top_goal_wrong_switch_count": _safe_mean(present(top_goal_wrong_switches)),
        "mean_cancel_count": _safe_mean(present(cancels)),
        "mean_timeout_count": _safe_mean(present(timeouts)),
    }
    return {column: _stringify(row.get(column)) for column in DEFAULT_COLUMNS}


def export_blocks(input_path, output_path, include_all=False, autonomy_mode="shared_autonomy", object_map_yaml=""):
    trials = _load_trials(input_path)
    if not include_all:
        trials = [trial for trial in trials if _include_in_analysis(trial)]

    grouped = defaultdict(list)
    label_to_candidate_id = _load_label_to_candidate_id(object_map_yaml or _default_object_map_path())
    for trial in trials:
        grouped[_group_key(trial)].append(trial)

    rows = []
    for key in sorted(grouped.keys()):
        group_trials = sorted(
            grouped[key],
            key=lambda trial: (
                int(trial.get("trial_index_within_block") or 0),
                str(trial.get("start_time_iso") or ""),
            ),
        )
        rows.append(
            _build_block_row(
                group_trials,
                autonomy_mode=autonomy_mode,
                label_to_candidate_id=label_to_candidate_id,
            )
        )

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DEFAULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="Path to a user_study_trials_*.jsonl file")
    parser.add_argument(
        "--log-dir",
        default=os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            "logs",
        ),
        help="Directory to search when path is omitted",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Destination CSV path. Defaults to <input>_block_analysis.csv",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include administrative or incomplete rows that are normally excluded from block analysis export.",
    )
    parser.add_argument(
        "--autonomy-mode",
        default="shared_autonomy",
        help="Label to store in the autonomy_mode column.",
    )
    parser.add_argument(
        "--object-map-yaml",
        default=_default_object_map_path(),
        help="Object map YAML used to convert completion labels to candidate ids.",
    )
    args = parser.parse_args()

    input_path = args.path or _latest_trial_log(os.path.expanduser(args.log_dir))
    if not input_path:
        print("No user study trial log found.", file=sys.stderr)
        return 2
    if not os.path.exists(input_path):
        print("Log file does not exist: {}".format(input_path), file=sys.stderr)
        return 2

    output_path = os.path.expanduser(args.output) if args.output else _default_output_path(input_path)
    try:
        row_count = export_blocks(
            input_path,
            output_path,
            include_all=args.include_all,
            autonomy_mode=args.autonomy_mode,
            object_map_yaml=os.path.expanduser(args.object_map_yaml),
        )
    except Exception as exc:
        print("Failed to export block analysis CSV: {}".format(exc), file=sys.stderr)
        return 1

    print("Exported {} block rows to {}".format(row_count, output_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
