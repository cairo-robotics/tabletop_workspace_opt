#!/usr/bin/env python3
"""Calibrate the explainable CASPER motion score from physical prediction logs."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from casper_offline_common import candidate_positions, number, read_jsonl, xy
from optimize_casper_layout_offline import candidate_motion_score, corridor_metrics


FEATURE_NAMES = ("alignment", "progress", "gated_endpoint_proximity", "negative_corridor_penalty")
DEFAULT_WEIGHTS = np.asarray([0.55, 0.30, 0.15, 0.10], dtype=np.float64)


def parse_run(value):
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("run must be LABEL:PREDICTION_JSONL:TRIAL_JSONL")
    return tuple(parts)


def parse_replay_run(value):
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "replay run must be LABEL:PREDICTION_JSONL:REPLAY_JSONL"
        )
    return tuple(parts)


def trial_target_label(trial):
    return str(
        trial.get("selected_grasp_label_at_end")
        or trial.get("final_inferred_goal")
        or trial.get("committed_goal_label")
        or ""
    )


def load_pick_trials(path):
    rows = []
    for trial in read_jsonl([path]):
        if trial.get("step_id") != "select_sandwich_item":
            continue
        start = number(trial.get("start_time_sec"))
        end = number(trial.get("end_time_sec"))
        commit = number(trial.get("time_to_commit_sec"))
        if start is None or end is None or commit is None:
            continue
        rows.append({
            "trial_id": str(trial.get("trial_id") or ""),
            "start": start,
            "end": end,
            "commit": start + commit,
            "target_label": trial_target_label(trial),
            "target_name": str(trial.get("final_inferred_object_name") or ""),
        })
    return rows


def prediction_stamp(row):
    timing = row.get("timing") or {}
    return number(
        row.get("prediction_publish_stamp_sec"),
        number(timing.get("prediction_publish_stamp_sec")),
    )


def match_trial(stamp, trials):
    matches = [trial for trial in trials if trial["start"] <= stamp <= trial["commit"]]
    return matches[0] if len(matches) == 1 else None


def resolve_target_id(trial, candidates):
    target_label = trial["target_label"]
    target_name = trial["target_name"]
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or "")
        labels = {
            str(candidate.get("grasp_complete_label") or ""),
            str(candidate.get("label") or ""),
        }
        names = {
            str(candidate.get("object_name") or ""),
            str(candidate.get("name") or ""),
        }
        if target_label and target_label in labels:
            return candidate_id
        if target_name and target_name in names:
            return candidate_id
    return ""


def feature_matrix(candidates, summary, args):
    positions = candidate_positions(candidates)
    start = xy((summary or {}).get("start_xyz") or {})
    endpoint = xy((summary or {}).get("end_xyz") or {})
    if start is None or endpoint is None or len(positions) < 2:
        return None, None
    objects = [candidate for candidate in candidates if str(candidate.get("candidate_id") or "") in positions]
    corridor = corridor_metrics(objects, start, args)
    intrusion = {candidate_id: 0.0 for candidate_id in positions}
    for crossing in corridor["corridor_crossings"]:
        candidate_id = str(crossing["target_candidate_id"])
        intrusion[candidate_id] += float(crossing["intrusion_m"])
    ids = sorted(positions, key=int)
    matrix = []
    for candidate_id in ids:
        _score, terms = candidate_motion_score(
            start,
            endpoint,
            positions[candidate_id],
            intrusion[candidate_id],
            args,
        )
        matrix.append([
            terms["alignment"],
            terms["progress"],
            terms["gated_endpoint_proximity"],
            -terms["corridor_penalty"],
        ])
    return ids, np.asarray(matrix, dtype=np.float64)


def build_events(run_specs, args):
    events = []
    counters = {"prediction_rows": 0, "matched_precommit": 0, "skipped": 0}
    for run_label, prediction_path, trial_path in run_specs:
        trials = load_pick_trials(trial_path)
        for prediction in read_jsonl([prediction_path]):
            if prediction.get("record_type") != "prediction" or prediction.get("prediction_failed"):
                continue
            counters["prediction_rows"] += 1
            stamp = prediction_stamp(prediction)
            trial = match_trial(stamp, trials) if stamp is not None else None
            candidates = prediction.get("candidates") or []
            predicted_id = str(prediction.get("predicted_candidate_id") or "")
            if trial is None or predicted_id == "":
                counters["skipped"] += 1
                continue
            ids, matrix = feature_matrix(candidates, prediction.get("trajectory_summary") or {}, args)
            target_id = resolve_target_id(trial, candidates)
            if ids is None or predicted_id not in ids or target_id not in ids:
                counters["skipped"] += 1
                continue
            events.append({
                "run": run_label,
                "trial_id": trial["trial_id"],
                "stamp": stamp,
                "candidate_ids": ids,
                "features": matrix,
                "predicted_index": ids.index(predicted_id),
                "target_index": ids.index(target_id),
                "predicted_candidate_id": predicted_id,
                "target_candidate_id": target_id,
                "vlm_correct": predicted_id == target_id,
            })
            counters["matched_precommit"] += 1
    return events, counters


def replay_trajectory_summary(source):
    history = source.get("trajectory_history") or []
    if not history:
        return {}
    start = xy(history[0])
    endpoint = xy(history[-1])
    if start is None or endpoint is None:
        return {}
    return {
        "start_xyz": {"x": start[0], "y": start[1]},
        "end_xyz": {"x": endpoint[0], "y": endpoint[1]},
    }


def build_replay_events(run_specs, args):
    events = []
    counters = {"prediction_rows": 0, "matched_replay": 0, "skipped": 0}
    for run_label, prediction_path, replay_path in run_specs:
        replay_by_episode = {
            str(row.get("episode_id") or ""): row
            for row in read_jsonl([replay_path])
        }
        for prediction in read_jsonl([prediction_path]):
            if prediction.get("prediction_failed"):
                continue
            counters["prediction_rows"] += 1
            source = (
                prediction.get("source_row")
                or replay_by_episode.get(str(prediction.get("episode_id") or ""))
                or {}
            )
            candidates = source.get("candidates") or []
            predicted_id = str(prediction.get("predicted_candidate_id") or "")
            target_id = str(
                prediction.get("correct_candidate_id")
                or source.get("correct_candidate_id")
                or ""
            )
            ids, matrix = feature_matrix(
                candidates,
                replay_trajectory_summary(source),
                args,
            )
            if (
                ids is None
                or predicted_id not in ids
                or target_id not in ids
            ):
                counters["skipped"] += 1
                continue
            events.append({
                "run": run_label,
                "trial_id": str(prediction.get("episode_id") or ""),
                "stamp": float(source.get("trajectory_progress_fraction") or 0.0),
                "candidate_ids": ids,
                "features": matrix,
                "predicted_index": ids.index(predicted_id),
                "target_index": ids.index(target_id),
                "predicted_candidate_id": predicted_id,
                "target_candidate_id": target_id,
                "vlm_correct": predicted_id == target_id,
            })
            counters["matched_replay"] += 1
    return events, counters


def event_nll(weights, event):
    logits = event["features"].dot(weights)
    logits -= np.max(logits)
    return float(-logits[event["predicted_index"]] + math.log(np.exp(logits).sum()))


def probabilities(scores):
    logits = np.asarray(scores, dtype=np.float64)
    logits -= np.max(logits)
    values = np.exp(logits)
    return values / np.sum(values)


def fit_weights(events, regularization):
    def objective(weights):
        loss = sum(event_nll(weights, event) for event in events) / float(len(events))
        return loss + regularization * float(np.sum((weights - DEFAULT_WEIGHTS) ** 2))

    result = minimize(
        objective,
        DEFAULT_WEIGHTS.copy(),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(FEATURE_NAMES),
    )
    if not result.success:
        raise RuntimeError("score calibration failed: {}".format(result.message))
    return np.asarray(result.x, dtype=np.float64), float(result.fun)


def evaluate(events, weights):
    predicted_matches = 0
    intended_matches = 0
    nll = 0.0
    intended_margins = []
    intended_probabilities = []
    entropies = []
    for event in events:
        scores = event["features"].dot(weights)
        probability = probabilities(scores)
        choice = int(np.argmax(scores))
        predicted_matches += int(choice == event["predicted_index"])
        intended_matches += int(choice == event["target_index"])
        nll += event_nll(weights, event)
        distractors = np.delete(scores, event["target_index"])
        intended_margins.append(float(scores[event["target_index"]] - np.max(distractors)))
        intended_probabilities.append(float(probability[event["target_index"]]))
        entropies.append(float(-np.sum(probability * np.log(np.maximum(probability, 1e-12)))))
    count = float(max(1, len(events)))
    return {
        "events": len(events),
        "vlm_choice_accuracy": predicted_matches / count,
        "intended_target_accuracy": intended_matches / count,
        "mean_nll": nll / count,
        "intended_margin_mean": float(np.mean(intended_margins)) if intended_margins else None,
        "intended_margin_p10": float(np.quantile(intended_margins, 0.10)) if intended_margins else None,
        "intended_probability_mean": float(np.mean(intended_probabilities)) if intended_probabilities else None,
        "intended_probability_p10": float(np.quantile(intended_probabilities, 0.10)) if intended_probabilities else None,
        "prediction_entropy_mean": float(np.mean(entropies)) if entropies else None,
    }


def cross_validate(events, regularization):
    folds = []
    out_of_fold = []
    for held_out in sorted({event["run"] for event in events}):
        train = [event for event in events if event["run"] != held_out]
        validation = [event for event in events if event["run"] == held_out]
        if not train or not validation:
            continue
        weights, _loss = fit_weights(train, regularization)
        folds.append({
            "held_out_run": held_out,
            "train_events": len(train),
            "weights": dict(zip(FEATURE_NAMES, weights.tolist())),
            "validation": evaluate(validation, weights),
        })
        for event in validation:
            scores = event["features"].dot(weights)
            probability = probabilities(scores)
            distractors = np.delete(scores, event["target_index"])
            out_of_fold.append({
                "run": held_out,
                "vlm_correct": event["vlm_correct"],
                "intended_score_margin": float(
                    scores[event["target_index"]] - np.max(distractors)
                ),
                "intended_probability": float(probability[event["target_index"]]),
            })
    return folds, out_of_fold


def calibrate_margin_threshold(rows, minimum_precision):
    if not rows:
        return None
    candidates = sorted({row["intended_score_margin"] for row in rows})
    candidates = [candidates[0] - 1e-9] + candidates + [candidates[-1] + 1e-9]
    evaluations = []
    positives = sum(bool(row["vlm_correct"]) for row in rows)
    for threshold in candidates:
        selected = [row for row in rows if row["intended_score_margin"] >= threshold]
        true_positive = sum(bool(row["vlm_correct"]) for row in selected)
        precision = true_positive / float(len(selected)) if selected else 1.0
        recall = true_positive / float(positives) if positives else 0.0
        f1 = 0.0 if precision + recall <= 0.0 else 2.0 * precision * recall / (precision + recall)
        evaluations.append({
            "threshold": threshold,
            "selected_events": len(selected),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    feasible = [row for row in evaluations if row["precision"] >= minimum_precision and row["selected_events"] > 0]
    if feasible:
        selected = max(feasible, key=lambda row: (row["recall"], row["f1"], -row["threshold"]))
        method = "minimum_precision_then_max_recall"
    else:
        selected = max(evaluations, key=lambda row: (row["f1"], row["precision"], row["recall"]))
        method = "max_f1_fallback"
    return {
        "method": method,
        "minimum_precision": minimum_precision,
        **selected,
    }


def calibrate_probability_threshold(rows, minimum_precision):
    converted = [
        {"intended_score_margin": row["intended_probability"], "vlm_correct": row["vlm_correct"]}
        for row in rows
    ]
    result = calibrate_margin_threshold(converted, minimum_precision)
    if result is not None:
        result["threshold"] = min(1.0, max(0.0, result["threshold"]))
    return result


def write_event_csv(path, events, weights):
    fields = [
        "run", "trial_id", "stamp", "target_candidate_id", "predicted_candidate_id",
        "vlm_correct", "fitted_choice_candidate_id", "fitted_matches_vlm", "fitted_matches_target",
        "intended_score_margin",
        "intended_probability", "prediction_entropy",
    ] + list(FEATURE_NAMES)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for event in events:
            scores = event["features"].dot(weights)
            probability = probabilities(scores)
            choice = int(np.argmax(scores))
            distractors = np.delete(scores, event["target_index"])
            row = {
                "run": event["run"],
                "trial_id": event["trial_id"],
                "stamp": event["stamp"],
                "target_candidate_id": event["target_candidate_id"],
                "predicted_candidate_id": event["predicted_candidate_id"],
                "vlm_correct": event["vlm_correct"],
                "fitted_choice_candidate_id": event["candidate_ids"][choice],
                "fitted_matches_vlm": choice == event["predicted_index"],
                "fitted_matches_target": choice == event["target_index"],
                "intended_score_margin": scores[event["target_index"]] - np.max(distractors),
                "intended_probability": probability[event["target_index"]],
                "prediction_entropy": -np.sum(probability * np.log(np.maximum(probability, 1e-12))),
            }
            target_features = event["features"][event["target_index"]]
            row.update(dict(zip(FEATURE_NAMES, target_features.tolist())))
            writer.writerow(row)


def plot_weights(path, full_weights, folds):
    labels = list(FEATURE_NAMES)
    fig, ax = plt.subplots(figsize=(9, 5))
    x_values = np.arange(len(labels))
    for fold in folds:
        values = [fold["weights"][name] for name in labels]
        ax.plot(x_values, values, color="#9AA0A6", alpha=0.55, marker="o")
    ax.plot(x_values, full_weights, color="#3478D4", linewidth=2.5, marker="o", label="all runs")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Non-negative fitted weight")
    ax.set_title("CASPER Motion-Score Calibration Across Held-Out Runs")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_run, default=[])
    parser.add_argument(
        "--replay-run",
        action="append",
        type=parse_replay_run,
        default=[],
        help="LABEL:PREDICTION_JSONL:REPLAY_JSONL",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--regularization", type=float, default=0.05)
    parser.add_argument("--minimum-correct-precision", type=float, default=0.80)
    parser.add_argument("--score-displacement-gate-m", type=float, default=0.05)
    parser.add_argument("--score-endpoint-scale-m", type=float, default=0.50)
    parser.add_argument("--endpoint-margin-scale-m", type=float, default=0.10)
    parser.add_argument("--trajectory-corridor-radius-m", type=float, default=0.035)
    parser.add_argument("--corridor-projection-min", type=float, default=0.05)
    parser.add_argument("--corridor-projection-max", type=float, default=0.95)
    parser.add_argument("--object-radius-m", type=float, default=0.03)
    args = parser.parse_args()
    if args.regularization < 0.0:
        raise ValueError("--regularization must be non-negative")
    if not 0.0 < args.minimum_correct_precision <= 1.0:
        raise ValueError("--minimum-correct-precision must be in (0, 1]")
    score_args = SimpleNamespace(
        score_alignment_weight=DEFAULT_WEIGHTS[0],
        score_progress_weight=DEFAULT_WEIGHTS[1],
        score_endpoint_weight=DEFAULT_WEIGHTS[2],
        score_corridor_weight=DEFAULT_WEIGHTS[3],
        score_displacement_gate_m=args.score_displacement_gate_m,
        score_endpoint_scale_m=args.score_endpoint_scale_m,
        endpoint_margin_scale_m=args.endpoint_margin_scale_m,
        trajectory_corridor_radius_m=args.trajectory_corridor_radius_m,
        corridor_projection_min=args.corridor_projection_min,
        corridor_projection_max=args.corridor_projection_max,
        object_radius_m=args.object_radius_m,
    )
    if not args.run and not args.replay_run:
        raise ValueError("provide at least one --run or --replay-run")
    events, counters = build_events(args.run, score_args)
    replay_events, replay_counters = build_replay_events(args.replay_run, score_args)
    events.extend(replay_events)
    counters["replay"] = replay_counters
    if len(events) < 10:
        raise RuntimeError("fewer than 10 matched pre-commit prediction events")

    weights, objective = fit_weights(events, args.regularization)
    folds, out_of_fold = cross_validate(events, args.regularization)
    threshold = calibrate_margin_threshold(out_of_fold, args.minimum_correct_precision)
    probability_threshold = calibrate_probability_threshold(
        out_of_fold,
        args.minimum_correct_precision,
    )
    weight_sum = float(np.sum(weights))
    normalized = weights / weight_sum if weight_sum > 1e-12 else weights
    output = {
        "version": "casper_motion_score_calibration_v1",
        "features": list(FEATURE_NAMES),
        "runs": [run[0] for run in args.run],
        "replay_runs": [run[0] for run in args.replay_run],
        "counters": counters,
        "regularization": args.regularization,
        "weights": dict(zip(FEATURE_NAMES, weights.tolist())),
        "normalized_weights": dict(zip(FEATURE_NAMES, normalized.tolist())),
        "training_objective": objective,
        "default_weights_all_events": evaluate(events, DEFAULT_WEIGHTS),
        "all_events": evaluate(events, weights),
        "cross_validation": folds,
        "out_of_fold_margin_threshold": threshold,
        "out_of_fold_probability_threshold": probability_threshold,
        "recommended_optimizer_arguments": {
            "score_alignment_weight": float(weights[0]),
            "score_progress_weight": float(weights[1]),
            "score_endpoint_weight": float(weights[2]),
            "score_corridor_weight": float(weights[3]),
            "required_score_margin": None if threshold is None else threshold["threshold"],
            "required_target_probability": (
                None if probability_threshold is None else probability_threshold["threshold"]
            ),
        },
    }
    output_dir = Path(os.path.expanduser(args.output_dir)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "casper_motion_score_calibration.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    write_event_csv(output_dir / "casper_motion_score_events.csv", events, weights)
    plot_weights(output_dir / "casper_motion_score_weights.png", weights, folds)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    main()
