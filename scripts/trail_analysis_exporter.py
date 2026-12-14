#!/usr/bin/env python3
"""Export user study trial logs to a questionnaire-friendly analysis CSV."""

import argparse
import csv
from datetime import datetime
import glob
import json
import os
import sys
import yaml


DEFAULT_COLUMNS = [
    "trial_id",
    "session_id",
    "participant_id",
    "condition_id",
    "layout_condition",
    "block_id",
    "trial_index_within_block",
    "task_id",
    "task_name",
    "step_id",
    "step_index",
    "step_title",
    "step_role",
    "analysis_focus",
    "command",
    "target_source",
    "target_completion_label",
    "target_completion_labels",
    "target_candidate_ids",
    "target_completion_category",
    "target_completion_categories",
    "start_time_iso",
    "end_time_iso",
    "duration_sec",
    "time_to_commit_sec",
    "time_to_first_correct_lock_sec",
    "time_teleop",
    "autonomous_time_sec",
    "teleop_time_sec",
    "teleop_distance_m",
    "autonomous_distance_m",
    "teleop_distance_proportion",
    "avg_teleop_entropy",
    "confirmation_count",
    "cancel_count",
    "timeout_count",
    "auto_stalled_count",
    "ik_safety_reject_count",
    "intent_locked_count",
    "top_goal_switch_count",
    "distribution_snapshot_count",
    "max_top_probability",
    "casper_prediction_count",
    "casper_confident_count",
    "casper_self_consistency_confident_count",
    "casper_temporal_gate_blocked_count",
    "casper_temporal_stable_count",
    "casper_intent_switch_count",
    "casper_distinct_intents",
    "casper_mean_latency_sec",
    "casper_latest_candidate_id",
    "casper_latest_confidence",
    "casper_agreement_with_top_goal_count",
    "casper_agreement_with_top_goal_rate",
    "casper_final_matches_target",
    "casper_first_target_prediction_sec",
    "casper_first_confident_prediction_sec",
    "casper_first_confident_before_commit",
    "casper_first_confident_target_prediction_sec",
    "casper_first_confident_target_before_commit",
    "casper_first_confident_target_delay_after_commit_sec",
    "casper_first_stable_target_prediction_sec",
    "casper_wrong_confident_count",
    "casper_wrong_confident_rate",
    "casper_wrong_confident_before_commit_count",
    "casper_wrong_confident_before_commit_rate",
    "promptdp_prediction_count",
    "promptdp_confident_count",
    "promptdp_intent_switch_count",
    "promptdp_distinct_intents",
    "promptdp_mean_latency_sec",
    "promptdp_latest_candidate_id",
    "promptdp_latest_confidence",
    "promptdp_agreement_with_top_goal_count",
    "promptdp_agreement_with_top_goal_rate",
    "promptdp_final_matches_target",
    "promptdp_first_target_prediction_sec",
    "promptdp_first_confident_prediction_sec",
    "promptdp_first_confident_before_commit",
    "promptdp_first_confident_target_prediction_sec",
    "promptdp_first_confident_target_before_commit",
    "promptdp_first_confident_target_delay_after_commit_sec",
    "promptdp_first_stable_target_prediction_sec",
    "promptdp_wrong_confident_count",
    "promptdp_wrong_confident_rate",
    "promptdp_wrong_confident_before_commit_count",
    "promptdp_wrong_confident_before_commit_rate",
    "promptdp_precommit_prediction_count",
    "promptdp_precommit_confident_count",
    "promptdp_precommit_final_candidate_id",
    "promptdp_precommit_final_confidence",
    "promptdp_precommit_final_matches_target",
    "promptdp_precommit_intent_switch_count",
    "promptdp_precommit_distinct_intents",
    "promptdp_precommit_first_target_prediction_sec",
    "promptdp_precommit_first_confident_prediction_sec",
    "promptdp_precommit_first_confident_target_prediction_sec",
    "promptdp_precommit_first_stable_target_prediction_sec",
    "promptdp_precommit_wrong_confident_count",
    "promptdp_precommit_wrong_confident_rate",
    "pomdp_precommit_prediction_count",
    "pomdp_precommit_confident_count",
    "pomdp_precommit_final_candidate_id",
    "pomdp_precommit_final_confidence",
    "pomdp_precommit_final_matches_target",
    "pomdp_precommit_intent_switch_count",
    "pomdp_precommit_distinct_intents",
    "pomdp_precommit_first_target_prediction_sec",
    "pomdp_precommit_first_confident_prediction_sec",
    "pomdp_precommit_first_confident_target_prediction_sec",
    "pomdp_precommit_first_stable_target_prediction_sec",
    "pomdp_precommit_wrong_confident_count",
    "pomdp_precommit_wrong_confident_rate",
    "top_goal_first_target_sec",
    "top_goal_first_stable_target_sec",
    "top_goal_wrong_switch_count",
    "top_goal_label_at_end",
    "top_probability_at_end",
    "selected_grasp_label_at_end",
    "final_inferred_goal",
    "final_inferred_object_name",
    "final_inferred_category",
    "analysis_outcome",
    "correct_inference",
    "success",
    "failure_reason",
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


def _analysis_focus(task_id, step_id):
    task_value = str(task_id or "").strip().lower()
    role = _step_role(step_id)
    if task_value == "lego_sorting":
        if role == "pickup":
            return "acquisition"
        if role == "destination":
            return "intent_inference"
    if role == "destination":
        return "intent_inference"
    if role == "pickup":
        return "acquisition"
    return "other"


def _latest_trial_log(log_dir):
    candidates = sorted(glob.glob(os.path.join(log_dir, "user_study_trials_*.jsonl")))
    return candidates[-1] if candidates else ""


def _default_output_path(input_path):
    root, _ = os.path.splitext(input_path)
    return root + "_analysis.csv"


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
            trials.append(payload)
    return trials


def _load_prediction_rows(path):
    if not path:
        return []
    return _load_trials(path)


def _prediction_timestamp_sec(row):
    value = str(row.get("timestamp") or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except Exception:
        return None


def _enrich_pomdp_predictions(trials, prediction_rows):
    timed_rows = []
    for row in prediction_rows:
        stamp_sec = _prediction_timestamp_sec(row)
        if stamp_sec is not None:
            timed_rows.append((stamp_sec, row))
    timed_rows.sort(key=lambda item: item[0])

    for trial in trials:
        start_sec = _float_or_none(trial.get("start_time_sec"))
        duration_sec = _float_or_none(trial.get("duration_sec"))
        if start_sec is None or duration_sec is None:
            continue
        end_sec = start_sec + max(0.0, duration_sec)
        predictions = []
        for stamp_sec, payload in timed_rows:
            if stamp_sec < start_sec:
                continue
            if stamp_sec > end_sec:
                break
            qmdp = payload.get("qmdp_assistance") or {}
            predictions.append(
                {
                    "t_rel_sec": max(0.0, stamp_sec - start_sec),
                    "predicted_candidate_id": str(
                        payload.get("predicted_candidate_id") or ""
                    ).strip(),
                    "model_confidence": _float_or_none(
                        payload.get("model_confidence"), default=0.0
                    ),
                    "confidence_margin": _float_or_none(
                        payload.get("confidence_margin"), default=0.0
                    ),
                    "algorithm_version": str(
                        payload.get("algorithm_version") or ""
                    ),
                    "observation_model": str(
                        payload.get("observation_model") or ""
                    ),
                    "observation_mode": str(
                        payload.get("observation_mode") or ""
                    ),
                    "inference_frozen": bool(
                        payload.get("inference_frozen", False)
                    ),
                    "confident": bool(payload.get("confident", False)),
                    "latency_sec_total": _float_or_none(
                        payload.get("latency_sec_total"), default=0.0
                    ),
                    "top_goal_candidate_id": str(
                        payload.get("top_goal_candidate_id") or ""
                    ).strip(),
                    "agrees_with_top_goal": bool(
                        payload.get("agrees_with_online", False)
                    ),
                    "policy_backend": str(
                        qmdp.get("selected_backend") or ""
                    ),
                    "assisted_action_xyz": payload.get(
                        "assisted_action_xyz"
                    )
                    or [],
                }
            )
        if not predictions:
            continue
        trial["promptdp_predictions"] = predictions
        trial["promptdp_prediction_count"] = len(predictions)
        trial["promptdp_confident_count"] = sum(
            bool(item.get("confident")) for item in predictions
        )
        trial["promptdp_intent_switch_count"] = _intent_switch_count(
            predictions
        )
        trial["promptdp_distinct_intents"] = _distinct_intents(predictions)
        latest = predictions[-1]
        trial["promptdp_latest_candidate_id"] = _predicted_id(latest)
        trial["promptdp_latest_confidence"] = latest.get(
            "model_confidence", 0.0
        )


def _stringify(value):
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _as_list(value):
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    return [value]


def _float_or_none(value, default=None):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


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


def _first_time(items, predicate):
    times = []
    for item in items:
        if not isinstance(item, dict) or not predicate(item):
            continue
        try:
            times.append(float(item.get("t_rel_sec")))
        except Exception:
            continue
    return "" if not times else min(times)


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
                    first_time = ""
            streak += 1
            if streak >= min_count:
                return first_time
        else:
            streak = 0
            first_time = None
    return ""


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
    precommit = _precommit_predictions(predictions, commit_sec)
    precommit_confident = [item for item in precommit if bool(item.get("confident"))]
    confident_before_commit = [
        item
        for item in confident
        if commit_sec is None or _float_or_none(item.get("t_rel_sec"), default=1e12) <= commit_sec
    ]
    wrong_confident = [
        item
        for item in confident
        if target_set and str(item.get("predicted_candidate_id") or "").strip() not in target_set
    ]
    wrong_confident_before_commit = [
        item
        for item in confident_before_commit
        if target_set and str(item.get("predicted_candidate_id") or "").strip() not in target_set
    ]
    precommit_latest = _latest_prediction(precommit)
    precommit_latest_id = _predicted_id(precommit_latest)
    precommit_latest_confidence = _float_or_none(precommit_latest.get("model_confidence"), default="")
    precommit_wrong_confident = [
        item
        for item in precommit_confident
        if target_set and _predicted_id(item) not in target_set
    ]
    first_confident_sec = _first_time(confident, lambda _item: True)
    first_confident_target_sec = _first_time(
        confident,
        lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
    )
    first_confident_before_commit = (
        ""
        if first_confident_sec == "" or commit_sec is None
        else bool(float(first_confident_sec) <= commit_sec)
    )
    first_confident_target_before_commit = (
        ""
        if first_confident_target_sec == "" or commit_sec is None
        else bool(float(first_confident_target_sec) <= commit_sec)
    )
    first_confident_target_delay_after_commit = ""
    if first_confident_target_sec != "" and commit_sec is not None and float(first_confident_target_sec) > commit_sec:
        first_confident_target_delay_after_commit = float(first_confident_target_sec) - commit_sec
    return {
        "{}_final_matches_target".format(prefix): bool(target_set and latest in target_set),
        "{}_first_target_prediction_sec".format(prefix): _first_time(
            predictions,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
        ),
        "{}_first_confident_prediction_sec".format(prefix): first_confident_sec,
        "{}_first_confident_before_commit".format(prefix): first_confident_before_commit,
        "{}_first_confident_target_prediction_sec".format(prefix): first_confident_target_sec,
        "{}_first_confident_target_before_commit".format(prefix): first_confident_target_before_commit,
        "{}_first_confident_target_delay_after_commit_sec".format(prefix): first_confident_target_delay_after_commit,
        "{}_first_stable_target_prediction_sec".format(prefix): _first_stable_time(
            confident,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
            min_count=2,
        ),
        "{}_wrong_confident_count".format(prefix): len(wrong_confident),
        "{}_wrong_confident_rate".format(prefix): (
            float(len(wrong_confident)) / float(len(confident)) if confident else ""
        ),
        "{}_wrong_confident_before_commit_count".format(prefix): len(wrong_confident_before_commit),
        "{}_wrong_confident_before_commit_rate".format(prefix): (
            float(len(wrong_confident_before_commit)) / float(len(confident_before_commit))
            if confident_before_commit
            else ""
        ),
        "{}_precommit_prediction_count".format(prefix): len(precommit),
        "{}_precommit_confident_count".format(prefix): len(precommit_confident),
        "{}_precommit_final_candidate_id".format(prefix): precommit_latest_id,
        "{}_precommit_final_confidence".format(prefix): precommit_latest_confidence,
        "{}_precommit_final_matches_target".format(prefix): bool(target_set and precommit_latest_id in target_set),
        "{}_precommit_intent_switch_count".format(prefix): _intent_switch_count(precommit),
        "{}_precommit_distinct_intents".format(prefix): _distinct_intents(precommit),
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
            else ""
        ),
    }


def _derived_metrics(trial, label_to_candidate_id):
    target_ids = _target_candidate_ids(trial, label_to_candidate_id)
    target_set = set(target_ids)
    casper_predictions = [item for item in _as_list(trial.get("casper_predictions")) if isinstance(item, dict)]
    promptdp_predictions = [item for item in _as_list(trial.get("promptdp_predictions")) if isinstance(item, dict)]
    intent_timeline = [item for item in _as_list(trial.get("intent_timeline")) if isinstance(item, dict)]
    confident = [item for item in casper_predictions if bool(item.get("confident"))]
    commit_sec = _float_or_none(trial.get("time_to_commit_sec"))
    confident_before_commit = [
        item
        for item in confident
        if commit_sec is None or _float_or_none(item.get("t_rel_sec"), default=1e12) <= commit_sec
    ]
    wrong_confident = [
        item
        for item in confident
        if target_set and str(item.get("predicted_candidate_id") or "").strip() not in target_set
    ]
    wrong_confident_before_commit = [
        item
        for item in confident_before_commit
        if target_set and str(item.get("predicted_candidate_id") or "").strip() not in target_set
    ]
    latest = str(trial.get("casper_latest_candidate_id") or "").strip()
    first_confident_sec = _first_time(confident, lambda _item: True)
    first_confident_target_sec = _first_time(
        confident,
        lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
    )
    first_confident_before_commit = (
        ""
        if first_confident_sec == "" or commit_sec is None
        else bool(float(first_confident_sec) <= commit_sec)
    )
    first_confident_target_before_commit = (
        ""
        if first_confident_target_sec == "" or commit_sec is None
        else bool(float(first_confident_target_sec) <= commit_sec)
    )
    first_confident_target_delay_after_commit = ""
    if first_confident_target_sec != "" and commit_sec is not None and float(first_confident_target_sec) > commit_sec:
        first_confident_target_delay_after_commit = float(first_confident_target_sec) - commit_sec
    metrics = {
        "target_candidate_ids": target_ids,
        "casper_final_matches_target": bool(target_set and latest in target_set),
        "casper_first_target_prediction_sec": _first_time(
            casper_predictions,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
        ),
        "casper_first_confident_prediction_sec": first_confident_sec,
        "casper_first_confident_before_commit": first_confident_before_commit,
        "casper_first_confident_target_prediction_sec": first_confident_target_sec,
        "casper_first_confident_target_before_commit": first_confident_target_before_commit,
        "casper_first_confident_target_delay_after_commit_sec": first_confident_target_delay_after_commit,
        "casper_first_stable_target_prediction_sec": _first_stable_time(
            confident,
            lambda item: str(item.get("predicted_candidate_id") or "").strip() in target_set,
            min_count=2,
        ),
        "casper_wrong_confident_count": len(wrong_confident),
        "casper_wrong_confident_rate": (
            float(len(wrong_confident)) / float(len(confident)) if confident else ""
        ),
        "casper_wrong_confident_before_commit_count": len(wrong_confident_before_commit),
        "casper_wrong_confident_before_commit_rate": (
            float(len(wrong_confident_before_commit)) / float(len(confident_before_commit))
            if confident_before_commit
            else ""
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


def _row_from_trial(trial, label_to_candidate_id):
    derived = _derived_metrics(trial, label_to_candidate_id)
    row = {}
    for column in DEFAULT_COLUMNS:
        if column == "analysis_outcome":
            row[column] = _analysis_outcome(trial)
            continue
        if column == "step_role":
            row[column] = _step_role(trial.get("step_id"))
            continue
        if column == "analysis_focus":
            row[column] = _analysis_focus(trial.get("task_id"), trial.get("step_id"))
            continue
        row[column] = _stringify(derived.get(column, trial.get(column)))
    return row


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


def export_trials(
    input_path,
    output_path,
    include_all=False,
    object_map_yaml="",
    pomdp_jsonl="",
):
    trials = _load_trials(input_path)
    if pomdp_jsonl:
        _enrich_pomdp_predictions(
            trials, _load_prediction_rows(pomdp_jsonl)
        )
    if not include_all:
        trials = [trial for trial in trials if _include_in_analysis(trial)]
    label_to_candidate_id = _load_label_to_candidate_id(object_map_yaml or _default_object_map_path())
    rows = [_row_from_trial(trial, label_to_candidate_id) for trial in trials]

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
        help="Destination CSV path. Defaults to <input>_analysis.csv",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include administrative or incomplete rows that are normally excluded from analysis export.",
    )
    parser.add_argument(
        "--object-map-yaml",
        default=_default_object_map_path(),
        help="Object map YAML used to convert completion labels to candidate ids.",
    )
    parser.add_argument(
        "--pomdp-jsonl",
        default="",
        help=(
            "Optional complete pomdp_predictions_*.jsonl stream. When set, "
            "it replaces capped per-trial prediction summaries."
        ),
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
        row_count = export_trials(
            input_path,
            output_path,
            include_all=args.include_all,
            object_map_yaml=os.path.expanduser(args.object_map_yaml),
            pomdp_jsonl=os.path.expanduser(args.pomdp_jsonl),
        )
    except Exception as exc:
        print("Failed to export analysis CSV: {}".format(exc), file=sys.stderr)
        return 1

    print("Exported {} trial rows to {}".format(row_count, output_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
