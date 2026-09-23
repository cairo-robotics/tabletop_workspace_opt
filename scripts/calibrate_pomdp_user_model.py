#!/usr/bin/env python3
"""Calibrate the MaxEnt joystick observation model from held-out trials."""

import argparse
import json
import math
import os
import random
from datetime import datetime

import numpy as np
import yaml


def _read_jsonl(paths):
    rows = []
    for path in paths:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _timestamp_sec(value):
    return datetime.fromisoformat(str(value)).timestamp()


def _selection_target(trial):
    for event in trial.get("events") or []:
        if (
            str(event.get("event") or "") == "confirm_accept"
            and str(event.get("stage") or "") == "selection"
            and str(event.get("node") or "") == "/apriltag_intent_grasp_bridge"
        ):
            return str(event.get("tag_id") or ""), float(event.get("stamp") or 0.0)
    return "", 0.0


def _build_trials(predictions, trial_rows):
    timed_predictions = []
    for row in predictions:
        if row.get("algorithm_version") != "pomdp_maxent_goal_region_v3":
            continue
        if not row.get("user_input_observation", {}).get("used_for_belief_update"):
            continue
        try:
            stamp = _timestamp_sec(row["timestamp"])
        except (KeyError, TypeError, ValueError):
            continue
        timed_predictions.append((stamp, row))
    timed_predictions.sort(key=lambda item: item[0])

    result = []
    for trial in trial_rows:
        if str(trial.get("step_id") or "") != "select_sandwich_item":
            continue
        target_id, selection_stamp = _selection_target(trial)
        if not target_id or selection_stamp <= 0.0:
            continue
        start = float(trial.get("start_time_sec") or 0.0)
        samples = []
        for stamp, row in timed_predictions:
            if stamp < start or stamp > selection_stamp:
                continue
            candidates = {}
            for candidate in row.get("candidates") or []:
                advantages = candidate.get("action_advantages") or []
                if advantages:
                    candidates[str(candidate.get("candidate_id") or "")] = np.asarray(
                        advantages, dtype=np.float64
                    )
            if target_id in candidates and len(candidates) > 1:
                samples.append(candidates)
        if samples:
            result.append(
                {
                    "trial_id": str(trial.get("trial_id") or ""),
                    "target_id": target_id,
                    "samples": samples,
                }
            )
    return result


def _action_probability(advantages, rationality, lapse):
    logits = np.asarray(advantages, dtype=np.float64) * float(rationality)
    logits -= float(np.max(logits))
    probabilities = np.exp(logits)
    probabilities /= max(float(np.sum(probabilities)), 1e-12)
    random_probability = 1.0 / float(len(probabilities))
    return (1.0 - float(lapse)) * float(probabilities[0]) + float(lapse) * random_probability


def _negative_log_likelihood(trials, rationality, lapse):
    losses = []
    for trial in trials:
        target = trial["target_id"]
        for candidates in trial["samples"]:
            probability = _action_probability(candidates[target], rationality, lapse)
            losses.append(-math.log(max(probability, 1e-12)))
    return float(np.mean(losses)) if losses else float("nan")


def _intent_metrics(trials, rationality, lapse):
    correct = 0
    target_probabilities = []
    for trial in trials:
        labels = sorted(trial["samples"][0])
        belief = np.ones(len(labels), dtype=np.float64) / float(len(labels))
        for candidates in trial["samples"]:
            if sorted(candidates) != labels:
                continue
            likelihood = np.asarray(
                [_action_probability(candidates[label], rationality, lapse) for label in labels],
                dtype=np.float64,
            )
            belief *= np.maximum(likelihood, 1e-12)
            belief /= max(float(np.sum(belief)), 1e-12)
        predicted = labels[int(np.argmax(belief))]
        target_index = labels.index(trial["target_id"])
        correct += int(predicted == trial["target_id"])
        target_probabilities.append(float(belief[target_index]))
    count = len(trials)
    return {
        "trials": count,
        "final_intent_accuracy": float(correct) / float(count) if count else 0.0,
        "mean_final_target_probability": (
            float(np.mean(target_probabilities)) if target_probabilities else 0.0
        ),
    }


def _sample_count(trials):
    return sum(len(trial["samples"]) for trial in trials)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-jsonl", nargs="+", required=True)
    parser.add_argument("--trial-jsonl", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics-output", default="")
    parser.add_argument("--rationality-min", type=float, default=2.0)
    parser.add_argument("--rationality-max", type=float, default=80.0)
    parser.add_argument("--rationality-steps", type=int, default=79)
    parser.add_argument("--lapse-values", default="0,0.025,0.05,0.075,0.10,0.15,0.20,0.25")
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    predictions = _read_jsonl(args.prediction_jsonl)
    trial_rows = _read_jsonl(args.trial_jsonl)
    trials = _build_trials(predictions, trial_rows)
    if len(trials) < 2:
        raise RuntimeError("need at least two completed v3 pick trials with action-advantage logs")

    rng = random.Random(args.seed)
    rng.shuffle(trials)
    validation_count = max(1, int(round(len(trials) * max(0.0, min(0.5, args.validation_fraction)))))
    validation_trials = trials[:validation_count]
    train_trials = trials[validation_count:]
    if not train_trials:
        train_trials = validation_trials

    rationalities = np.linspace(
        max(0.0, args.rationality_min),
        max(args.rationality_min, args.rationality_max),
        max(2, args.rationality_steps),
    )
    lapses = [max(0.0, min(1.0, float(value))) for value in args.lapse_values.split(",")]
    best = None
    for rationality in rationalities:
        for lapse in lapses:
            train_nll = _negative_log_likelihood(train_trials, rationality, lapse)
            item = (train_nll, float(rationality), float(lapse))
            if best is None or item < best:
                best = item

    train_nll, rationality, lapse = best
    validation_nll = _negative_log_likelihood(validation_trials, rationality, lapse)
    model = {
        "model_type": "pomdp_maxent_goal_region_user_model",
        "created_at": datetime.now().isoformat(),
        "weights": {
            "observation_rationality": rationality,
            "observation_lapse_probability": lapse,
            "temperature": 1.0,
            "user_action_step_m": 0.025,
        },
        "observation_model": "goal_region_maxent_fixed_step_action_policy",
    }
    output = os.path.abspath(os.path.expanduser(args.output))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        yaml.safe_dump(model, handle, sort_keys=False)

    metrics = {
        "prediction_jsonl": [os.path.abspath(os.path.expanduser(path)) for path in args.prediction_jsonl],
        "trial_jsonl": [os.path.abspath(os.path.expanduser(path)) for path in args.trial_jsonl],
        "train_trial_ids": [trial["trial_id"] for trial in train_trials],
        "validation_trial_ids": [trial["trial_id"] for trial in validation_trials],
        "train_samples": _sample_count(train_trials),
        "validation_samples": _sample_count(validation_trials),
        "observation_rationality": rationality,
        "observation_lapse_probability": lapse,
        "train_negative_log_likelihood": train_nll,
        "validation_negative_log_likelihood": validation_nll,
        "train_intent": _intent_metrics(train_trials, rationality, lapse),
        "validation_intent": _intent_metrics(validation_trials, rationality, lapse),
        "output": output,
    }
    if args.metrics_output:
        metrics_output = os.path.abspath(os.path.expanduser(args.metrics_output))
        os.makedirs(os.path.dirname(metrics_output), exist_ok=True)
        with open(metrics_output, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
