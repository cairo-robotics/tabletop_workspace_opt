#!/usr/bin/env python3
"""Train a grouped, layout-aware surrogate for CASPER outcomes and latency."""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from datetime import datetime

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from casper_offline_common import (
    candidate_choice_feature_dict,
    feature_dict,
    layout_fingerprint,
    read_jsonl,
)
from evaluate_casper_delay_replay import (
    load_label_map,
    load_trials,
    prediction_latency,
    prediction_observation_sec,
)


def discover_runs(logs_dir, max_pair_delta_sec=3.0):
    predictions = sorted(glob.glob(os.path.join(os.path.expanduser(logs_dir), "casper_online_predictions_*.jsonl")))
    trials = sorted(glob.glob(os.path.join(os.path.expanduser(logs_dir), "user_study_trials_*.jsonl")))

    def timestamp(path):
        match = re.search(r"(\d{8}_\d{6})", os.path.basename(path))
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").timestamp() if match else None

    trial_stamps = [(path, timestamp(path)) for path in trials]
    output = []
    for prediction_path in predictions:
        prediction_stamp = timestamp(prediction_path)
        candidates = [
            (abs(trial_stamp - prediction_stamp), trial_path)
            for trial_path, trial_stamp in trial_stamps
            if prediction_stamp is not None and trial_stamp is not None
            and os.path.basename(trial_path)[18:26] == os.path.basename(prediction_path)[26:34]
        ]
        if not candidates:
            continue
        delta, trial_path = min(candidates)
        if delta <= max_pair_delta_sec:
            output.append((prediction_path, trial_path))
    return output


def containing_trial(trials, stamp):
    matches = [trial for trial in trials if trial["start_sec"] <= stamp <= trial["end_sec"]]
    return min(matches, key=lambda trial: trial["end_sec"] - trial["start_sec"]) if matches else None


def prediction_failure_reason(row):
    reason = str(row.get("failure_reason") or row.get("reason") or "").strip()
    if not reason:
        raw = row.get("raw_predictions") or []
        if raw and isinstance(raw[0], dict):
            reason = str(raw[0].get("reason") or raw[0].get("raw_response") or "").strip()
    return reason


def is_system_prediction_failure(row):
    raw = row.get("raw_predictions") or []
    inferred_failure = bool(raw) and not str(row.get("predicted_candidate_id") or "") and all(
        str(item.get("reason") or "").strip().lower().startswith("prediction_failed:")
        for item in raw
        if isinstance(item, dict)
    )
    if not bool(row.get("prediction_failed")) and not inferred_failure:
        return False
    reason = prediction_failure_reason(row).lower()
    semantic_abstention = reason.startswith("no_intent:") or reason.startswith("prediction_failed: no_intent:")
    return not semantic_abstention


def choice_features(candidates, history, summary, prompt_style):
    rows = []
    candidate_ids = []
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or "")
        features = candidate_choice_feature_dict(
            candidates,
            candidate_id,
            history=history,
            summary=summary,
            prompt_style=prompt_style,
        )
        if candidate_id and features is not None:
            candidate_ids.append(candidate_id)
            rows.append(features)
    return candidate_ids, rows


def build_examples(runs, label_map, prompt_styles):
    examples = []
    diagnostics = []
    for prediction_path, trial_path in runs:
        trials = load_trials([trial_path], label_map, {"select_sandwich_item"})
        prediction_rows = read_jsonl([prediction_path])
        fullest_candidates = max(
            (row.get("candidates") or [] for row in prediction_rows),
            key=lambda candidates: len(candidates),
            default=[],
        )
        run_layout_group = layout_fingerprint(fullest_candidates)
        matched = 0
        system_failures = 0
        for row in prediction_rows:
            if str(row.get("record_type") or "prediction") != "prediction":
                continue
            prompt_style = str(row.get("prompt_style") or "unknown")
            if prompt_styles and prompt_style not in prompt_styles:
                continue
            if is_system_prediction_failure(row):
                system_failures += 1
                continue
            observation_stamp = prediction_observation_sec(row)
            if observation_stamp is None:
                continue
            trial = containing_trial(trials, observation_stamp)
            if trial is None:
                continue
            target = trial["target_candidate_id"]
            features = feature_dict(
                row.get("candidates") or [],
                target,
                history=row.get("trajectory_history"),
                summary=row.get("trajectory_summary"),
                prompt_style=prompt_style,
            )
            if features is None:
                continue
            predicted = str(row.get("predicted_candidate_id") or "")
            confident = bool(row.get("confident")) and not bool(row.get("prediction_failed"))
            outcome = "not_confident"
            if confident and predicted:
                outcome = "correct_confident" if predicted == target else "wrong_confident"
            candidates = row.get("candidates") or []
            choice_candidate_ids, choice_rows = choice_features(
                candidates,
                row.get("trajectory_history"),
                row.get("trajectory_summary"),
                prompt_style,
            )
            examples.append(
                {
                    "features": features,
                    "outcome": outcome,
                    "predicted_candidate_id": predicted or "__none__",
                    "choice_candidate_ids": choice_candidate_ids,
                    "choice_features": choice_rows,
                    "latency_sec": prediction_latency(row),
                    "layout_group": run_layout_group,
                    "target_candidate_id": target,
                    "source_primitive_id": "",
                    "source_prediction_jsonl": os.path.abspath(prediction_path),
                    "source_line_no": row["_line_no"],
                }
            )
            matched += 1
        diagnostics.append({
            "prediction_jsonl": prediction_path,
            "trial_jsonl": trial_path,
            "trials": len(trials),
            "examples": matched,
            "system_failures_skipped": system_failures,
        })
    return examples, diagnostics


def build_replay_examples(replay_runs, prompt_styles):
    examples = []
    diagnostics = []
    for prediction_path, replay_path in replay_runs:
        replay_by_episode = {
            str(row.get("episode_id") or ""): row
            for row in read_jsonl([replay_path])
        }
        matched = 0
        system_failures = 0
        for row in read_jsonl([prediction_path]):
            if is_system_prediction_failure(row):
                system_failures += 1
                continue
            source = row.get("source_row") or replay_by_episode.get(str(row.get("episode_id") or "")) or {}
            prompt_style = str(row.get("prompt_style") or source.get("prompt_style") or "unknown")
            if prompt_styles and prompt_style not in prompt_styles:
                continue
            candidates = source.get("candidates") or []
            target = str(row.get("correct_candidate_id") or source.get("correct_candidate_id") or "")
            if not candidates or not target:
                continue
            features = feature_dict(
                candidates,
                target,
                history=source.get("trajectory_history"),
                summary=source.get("trajectory_summary"),
                prompt_style=prompt_style,
            )
            if features is None:
                continue
            predicted = str(row.get("predicted_candidate_id") or "")
            confident = bool(row.get("confident"))
            outcome = "not_confident"
            if confident and predicted:
                outcome = "correct_confident" if predicted == target else "wrong_confident"
            choice_candidate_ids, choice_rows = choice_features(
                candidates,
                source.get("trajectory_history"),
                source.get("trajectory_summary"),
                prompt_style,
            )
            examples.append({
                "features": features,
                "outcome": outcome,
                "predicted_candidate_id": predicted or "__none__",
                "choice_candidate_ids": choice_candidate_ids,
                "choice_features": choice_rows,
                "latency_sec": float(row.get("latency_sec_wall") or 0.0),
                "layout_group": layout_fingerprint(candidates),
                "target_candidate_id": target,
                "source_primitive_id": str(source.get("source_primitive_id") or ""),
                "source_prediction_jsonl": os.path.abspath(prediction_path),
                "source_line_no": row.get("_line_no"),
            })
            matched += 1
        diagnostics.append({
            "prediction_jsonl": prediction_path,
            "replay_jsonl": replay_path,
            "source_type": "counterfactual_replay",
            "examples": matched,
            "system_failures_skipped": system_failures,
        })
    return examples, diagnostics


def split_indices(groups, validation_fraction, seed):
    indices = np.arange(len(groups))
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2 or validation_fraction <= 0.0:
        return indices, indices
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    return next(splitter.split(indices, groups=groups))


def grouped_cross_validation(classifier, latency_model, matrix, outcomes, latencies, groups, classes):
    fold_count = min(4, len(set(groups)))
    if fold_count < 2:
        return {}
    predictions = np.empty(len(outcomes), dtype=object)
    probabilities = np.zeros((len(outcomes), len(classes)), dtype=np.float64)
    latency_predictions = np.zeros(len(outcomes), dtype=np.float64)
    folds = []
    for fold_index, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=fold_count).split(matrix, outcomes, groups)):
        fold_classifier = clone(classifier).fit(matrix[train_idx], outcomes[train_idx])
        fold_latency = clone(latency_model).fit(matrix[train_idx], latencies[train_idx])
        predictions[val_idx] = fold_classifier.predict(matrix[val_idx])
        fold_probabilities = fold_classifier.predict_proba(matrix[val_idx])
        class_index = {label: index for index, label in enumerate(fold_classifier.classes_)}
        for output_index, label in enumerate(classes):
            if label in class_index:
                probabilities[val_idx, output_index] = fold_probabilities[:, class_index[label]]
        latency_predictions[val_idx] = fold_latency.predict(matrix[val_idx])
        folds.append({
            "fold": fold_index,
            "train_examples": int(len(train_idx)),
            "validation_examples": int(len(val_idx)),
            "validation_layouts": int(len(set(groups[val_idx]))),
        })
    probabilities = np.maximum(probabilities, 1e-9)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    return {
        "folds": folds,
        "accuracy": float(accuracy_score(outcomes, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(outcomes, predictions)),
        "macro_f1": float(f1_score(outcomes, predictions, average="macro")),
        "log_loss": float(log_loss(outcomes, probabilities, labels=classes)),
        "confusion_matrix_labels": list(classes),
        "confusion_matrix": confusion_matrix(outcomes, predictions, labels=classes).tolist(),
        "latency_mae_sec": float(mean_absolute_error(latencies, latency_predictions)),
    }


def grouped_classifier_cross_validation(classifier, matrix, labels, groups, classes):
    fold_count = min(4, len(set(groups)))
    if fold_count < 2:
        return {}
    predictions = np.empty(len(labels), dtype=object)
    probabilities = np.zeros((len(labels), len(classes)), dtype=np.float64)
    folds = []
    for fold_index, (train_idx, val_idx) in enumerate(
        GroupKFold(n_splits=fold_count).split(matrix, labels, groups)
    ):
        fold_classifier = clone(classifier).fit(matrix[train_idx], labels[train_idx])
        predictions[val_idx] = fold_classifier.predict(matrix[val_idx])
        fold_probabilities = fold_classifier.predict_proba(matrix[val_idx])
        class_index = {label: index for index, label in enumerate(fold_classifier.classes_)}
        for output_index, label in enumerate(classes):
            if label in class_index:
                probabilities[val_idx, output_index] = fold_probabilities[:, class_index[label]]
        folds.append({
            "fold": fold_index,
            "train_examples": int(len(train_idx)),
            "validation_examples": int(len(val_idx)),
            "validation_layouts": int(len(set(groups[val_idx]))),
        })
    probabilities = np.maximum(probabilities, 1e-9)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    return {
        "folds": folds,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=classes)),
        "confusion_matrix_labels": list(classes),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
    }


def fit_ood_scaler(matrix, scale_floor):
    scaler = StandardScaler().fit(matrix)
    scaler.scale_ = np.maximum(scaler.scale_, float(scale_floor))
    return scaler


def fit_conditional_choice(matrices, selected_indices, l2=0.1):
    feature_count = matrices[0].shape[1]

    def objective(weights):
        loss = 0.5 * float(l2) * float(np.dot(weights, weights))
        gradient = float(l2) * weights
        for matrix, selected in zip(matrices, selected_indices):
            utilities = matrix.dot(weights)
            probabilities = np.exp(utilities - logsumexp(utilities))
            loss += float(logsumexp(utilities) - utilities[selected])
            gradient += matrix.T.dot(probabilities)
            gradient -= matrix[selected]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(feature_count, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError("conditional choice training failed: {}".format(result.message))
    return np.asarray(result.x, dtype=np.float64), float(result.fun)


def fit_pairwise_choice(matrices, selected_indices, l2=0.1):
    """Fit a shared utility from winner-minus-loser comparisons.

    Each observed VLM selection contributes one comparison against every
    candidate it rejected. This makes the quantity used by layout search
    explicit: the utility margin between a candidate and its strongest rival.
    """
    feature_count = matrices[0].shape[1]

    def objective(weights):
        loss = 0.5 * float(l2) * float(np.dot(weights, weights))
        gradient = float(l2) * weights
        for matrix, selected in zip(matrices, selected_indices):
            winner = matrix[selected]
            differences = winner - np.delete(matrix, selected, axis=0)
            margins = differences.dot(weights)
            loss += float(np.sum(np.logaddexp(0.0, -margins)))
            inverse_probabilities = np.exp(-np.logaddexp(0.0, margins))
            gradient -= differences.T.dot(inverse_probabilities)
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(feature_count, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError("pairwise choice training failed: {}".format(result.message))
    return np.asarray(result.x, dtype=np.float64), float(result.fun)


def choice_probabilities(matrix, coefficients):
    utilities = matrix.dot(coefficients)
    return np.exp(utilities - logsumexp(utilities))


def choice_metrics(matrices, candidate_ids, selected_indices, coefficients):
    truth = []
    predicted = []
    losses = []
    for matrix, ids, selected in zip(matrices, candidate_ids, selected_indices):
        probabilities = choice_probabilities(matrix, coefficients)
        truth.append(ids[selected])
        predicted.append(ids[int(np.argmax(probabilities))])
        losses.append(-math.log(max(float(probabilities[selected]), 1e-12)))
    return {
        "examples": len(truth),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro")),
        "negative_log_likelihood": float(np.mean(losses)),
        "labels": sorted(set(truth) | set(predicted)),
        "confusion_matrix": confusion_matrix(
            truth,
            predicted,
            labels=sorted(set(truth) | set(predicted)),
        ).tolist(),
    }


def grouped_choice_cross_validation(matrices, candidate_ids, selected_indices, groups, l2):
    fold_count = min(4, len(set(groups)))
    if fold_count < 2:
        return {}
    truth = []
    predicted = []
    losses = []
    indices = np.arange(len(matrices))
    folds = []
    for fold_index, (train_idx, val_idx) in enumerate(
        GroupKFold(n_splits=fold_count).split(indices, groups=groups)
    ):
        coefficients, _loss = fit_conditional_choice(
            [matrices[index] for index in train_idx],
            [selected_indices[index] for index in train_idx],
            l2=l2,
        )
        for index in val_idx:
            probabilities = choice_probabilities(matrices[index], coefficients)
            selected = selected_indices[index]
            truth.append(candidate_ids[index][selected])
            predicted.append(candidate_ids[index][int(np.argmax(probabilities))])
            losses.append(-math.log(max(float(probabilities[selected]), 1e-12)))
        folds.append({
            "fold": fold_index,
            "train_examples": int(len(train_idx)),
            "validation_examples": int(len(val_idx)),
            "validation_layouts": int(len(set(groups[val_idx]))),
        })
    labels = sorted(set(truth) | set(predicted))
    return {
        "folds": folds,
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro")),
        "negative_log_likelihood": float(np.mean(losses)),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
    }


def grouped_layout_ranking_validation(
    matrices,
    candidate_ids,
    selected_indices,
    target_ids,
    groups,
    l2,
):
    """Measure whether held-out layout quality is ranked like actual VLM quality."""
    fold_count = min(4, len(set(groups)))
    if fold_count < 2:
        return {}
    indices = np.arange(len(matrices))
    predicted_correct = np.zeros(len(matrices), dtype=np.float64)
    actual_correct = np.zeros(len(matrices), dtype=np.float64)
    for train_idx, val_idx in GroupKFold(n_splits=fold_count).split(indices, groups=groups):
        coefficients, _loss = fit_pairwise_choice(
            [matrices[index] for index in train_idx],
            [selected_indices[index] for index in train_idx],
            l2=l2,
        )
        for index in val_idx:
            ids = candidate_ids[index]
            target = str(target_ids[index])
            probabilities = choice_probabilities(matrices[index], coefficients)
            predicted_correct[index] = (
                float(probabilities[ids.index(target)]) if target in ids else 0.0
            )
            actual_correct[index] = float(ids[selected_indices[index]] == target)

    layout_rows = []
    for layout_group in sorted(set(groups)):
        layout_indices = np.flatnonzero(groups == layout_group)
        layout_rows.append({
            "layout_group": str(layout_group),
            "examples": int(len(layout_indices)),
            "actual_accuracy": float(np.mean(actual_correct[layout_indices])),
            "predicted_correct_probability": float(np.mean(predicted_correct[layout_indices])),
        })
    actual = np.asarray([row["actual_accuracy"] for row in layout_rows])
    predicted = np.asarray([row["predicted_correct_probability"] for row in layout_rows])
    if len(layout_rows) >= 2 and np.ptp(actual) > 1e-12 and np.ptp(predicted) > 1e-12:
        correlation = float(spearmanr(actual, predicted).statistic)
    else:
        correlation = 0.0
    comparable = 0
    concordant = 0.0
    for first in range(len(layout_rows)):
        for second in range(first + 1, len(layout_rows)):
            actual_delta = actual[first] - actual[second]
            predicted_delta = predicted[first] - predicted[second]
            if abs(actual_delta) <= 1e-12:
                continue
            comparable += 1
            if actual_delta * predicted_delta > 0.0:
                concordant += 1.0
            elif abs(predicted_delta) <= 1e-12:
                concordant += 0.5
    return {
        "layouts": layout_rows,
        "spearman_rank_correlation": correlation,
        "pairwise_layout_concordance": (
            concordant / float(comparable) if comparable else 0.0
        ),
        "comparable_layout_pairs": comparable,
        "layout_probability_mae": float(np.mean(np.abs(predicted - actual))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", default=[], metavar=("PREDICTION_JSONL", "TRIAL_JSONL"))
    parser.add_argument(
        "--replay-run",
        nargs=2,
        action="append",
        default=[],
        metavar=("PREDICTION_JSONL", "REPLAY_JSONL"),
    )
    parser.add_argument("--logs-dir", default="", help="Auto-pair prediction and trial logs within three seconds.")
    parser.add_argument("--object-map", default=os.path.join(os.path.dirname(__file__), "..", "config", "apriltag_object_map.yaml"))
    parser.add_argument("--prompt-style", action="append", default=[])
    parser.add_argument("--trees", type=int, default=400)
    parser.add_argument("--classifier", choices=("extra_trees", "random_forest"), default="extra_trees")
    parser.add_argument("--min-samples-leaf", type=int, default=8)
    parser.add_argument("--choice-l2", type=float, default=10.0)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--ood-quantile", type=float, default=0.99)
    parser.add_argument(
        "--ood-scale-floor",
        type=float,
        default=0.01,
        help="Minimum feature scale used by Mahalanobis OOD detection.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics-output", required=True)
    parser.add_argument("--dataset-output", default="")
    args = parser.parse_args()
    if not 0.5 <= args.ood_quantile < 1.0:
        raise ValueError("--ood-quantile must be in [0.5, 1.0)")
    if args.ood_scale_floor <= 0.0:
        raise ValueError("--ood-scale-floor must be positive")
    if args.choice_l2 < 0.0:
        raise ValueError("--choice-l2 must be non-negative")

    runs = list(args.run)
    if args.logs_dir:
        runs.extend(discover_runs(args.logs_dir))
    runs = sorted(set((os.path.abspath(first), os.path.abspath(second)) for first, second in runs))
    replay_runs = sorted(set(
        (os.path.abspath(first), os.path.abspath(second))
        for first, second in args.replay_run
    ))
    if not runs and not replay_runs:
        raise RuntimeError("provide --run pairs, --replay-run pairs, or --logs-dir")
    label_map = load_label_map(args.object_map)
    examples, diagnostics = build_examples(runs, label_map, set(args.prompt_style))
    replay_examples, replay_diagnostics = build_replay_examples(replay_runs, set(args.prompt_style))
    examples.extend(replay_examples)
    diagnostics.extend(replay_diagnostics)
    if len(examples) < 20:
        raise RuntimeError("need at least 20 matched prediction examples; found {}".format(len(examples)))
    classes = sorted(set(item["outcome"] for item in examples))
    if len(classes) < 2:
        raise RuntimeError("surrogate training needs at least two outcome classes")

    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform([item["features"] for item in examples])
    outcomes = np.array([item["outcome"] for item in examples])
    predicted_candidates = np.array([item["predicted_candidate_id"] for item in examples])
    latencies = np.array([item["latency_sec"] for item in examples], dtype=np.float64)
    groups = np.array([item["layout_group"] for item in examples])
    train_idx, val_idx = split_indices(groups, args.validation_fraction, args.seed)

    choice_examples = [
        item for item in examples
        if item["predicted_candidate_id"] in item.get("choice_candidate_ids", [])
        and item.get("choice_features")
    ]
    if len(choice_examples) < 20:
        raise RuntimeError("need at least 20 non-abstaining candidate-choice examples")
    choice_vectorizer = DictVectorizer(sparse=False)
    flat_choice_matrix = choice_vectorizer.fit_transform([
        features
        for item in choice_examples
        for features in item["choice_features"]
    ])
    choice_scaler = StandardScaler().fit(flat_choice_matrix)
    flat_choice_matrix = choice_scaler.transform(flat_choice_matrix)
    choice_matrices = []
    choice_candidate_ids = []
    choice_selected_indices = []
    offset = 0
    for item in choice_examples:
        count = len(item["choice_features"])
        ids = item["choice_candidate_ids"]
        choice_matrices.append(flat_choice_matrix[offset:offset + count])
        choice_candidate_ids.append(ids)
        choice_selected_indices.append(ids.index(item["predicted_candidate_id"]))
        offset += count
    choice_groups = np.array([item["layout_group"] for item in choice_examples])
    choice_target_ids = np.array([item["target_candidate_id"] for item in choice_examples])
    choice_train_idx, choice_val_idx = split_indices(
        choice_groups,
        args.validation_fraction,
        args.seed,
    )
    validation_choice_coefficients, _validation_choice_loss = fit_conditional_choice(
        [choice_matrices[index] for index in choice_train_idx],
        [choice_selected_indices[index] for index in choice_train_idx],
        l2=args.choice_l2,
    )
    validation_choice_metrics = choice_metrics(
        [choice_matrices[index] for index in choice_val_idx],
        [choice_candidate_ids[index] for index in choice_val_idx],
        [choice_selected_indices[index] for index in choice_val_idx],
        validation_choice_coefficients,
    )
    choice_cross_validation = grouped_choice_cross_validation(
        choice_matrices,
        choice_candidate_ids,
        choice_selected_indices,
        choice_groups,
        args.choice_l2,
    )
    choice_coefficients, choice_loss = fit_conditional_choice(
        choice_matrices,
        choice_selected_indices,
        l2=args.choice_l2,
    )
    pairwise_choice_coefficients, pairwise_choice_loss = fit_pairwise_choice(
        choice_matrices,
        choice_selected_indices,
        l2=args.choice_l2,
    )
    pairwise_choice_metrics = choice_metrics(
        choice_matrices,
        choice_candidate_ids,
        choice_selected_indices,
        pairwise_choice_coefficients,
    )
    layout_ranking_validation = grouped_layout_ranking_validation(
        choice_matrices,
        choice_candidate_ids,
        choice_selected_indices,
        choice_target_ids,
        choice_groups,
        args.choice_l2,
    )

    classifier_class = ExtraTreesClassifier if args.classifier == "extra_trees" else RandomForestClassifier
    classifier_kwargs = {
        "n_estimators": max(50, args.trees),
        "min_samples_leaf": max(1, args.min_samples_leaf),
        "class_weight": "balanced" if args.classifier == "extra_trees" else "balanced_subsample",
        "random_state": args.seed,
        "n_jobs": -1,
    }
    classifier = classifier_class(**classifier_kwargs)
    candidate_classifier = classifier_class(**dict(classifier_kwargs, random_state=args.seed + 2))
    latency_model = RandomForestRegressor(
        n_estimators=max(50, args.trees // 2),
        min_samples_leaf=max(1, args.min_samples_leaf),
        random_state=args.seed + 1,
        n_jobs=-1,
    )
    classifier.fit(matrix[train_idx], outcomes[train_idx])
    candidate_classifier.fit(matrix[train_idx], predicted_candidates[train_idx])
    latency_model.fit(matrix[train_idx], latencies[train_idx])
    validation_ood_scaler = fit_ood_scaler(matrix[train_idx], args.ood_scale_floor)
    validation_ood_model = LedoitWolf().fit(validation_ood_scaler.transform(matrix[train_idx]))
    train_ood_distances = np.sqrt(np.maximum(0.0, validation_ood_model.mahalanobis(validation_ood_scaler.transform(matrix[train_idx]))))
    validation_ood_distances = np.sqrt(np.maximum(0.0, validation_ood_model.mahalanobis(validation_ood_scaler.transform(matrix[val_idx]))))
    validation_ood_threshold = float(np.quantile(train_ood_distances, args.ood_quantile))
    predicted = classifier.predict(matrix[val_idx])
    predicted_candidate = candidate_classifier.predict(matrix[val_idx])
    predicted_latency = latency_model.predict(matrix[val_idx])
    cross_validation = grouped_cross_validation(
        classifier, latency_model, matrix, outcomes, latencies, groups, classes
    )
    candidate_classes = sorted(set(predicted_candidates))
    candidate_cross_validation = grouped_classifier_cross_validation(
        candidate_classifier,
        matrix,
        predicted_candidates,
        groups,
        candidate_classes,
    )

    # Validation stays group-held-out, but the deployed package should use all
    # observed layouts after those metrics have been measured.
    classifier.fit(matrix, outcomes)
    candidate_classifier.fit(matrix, predicted_candidates)
    latency_model.fit(matrix, latencies)
    deployment_ood_scaler = fit_ood_scaler(matrix, args.ood_scale_floor)
    deployment_ood_model = LedoitWolf().fit(deployment_ood_scaler.transform(matrix))
    deployment_ood_distances = np.sqrt(
        np.maximum(0.0, deployment_ood_model.mahalanobis(deployment_ood_scaler.transform(matrix)))
    )
    deployment_ood_threshold = float(np.quantile(deployment_ood_distances, args.ood_quantile))

    package = {
        "version": "casper_outcome_surrogate_v4",
        "vectorizer": vectorizer,
        "classifier": classifier,
        "candidate_classifier": candidate_classifier,
        "candidate_choice_model": {
            "version": "conditional_logit_v1",
            "vectorizer": choice_vectorizer,
            "scaler": choice_scaler,
            "coefficients": choice_coefficients,
            "l2": float(args.choice_l2),
            "feature_names": list(choice_vectorizer.get_feature_names_out()),
        },
        "pairwise_choice_model": {
            "version": "pairwise_logit_v1",
            "vectorizer": choice_vectorizer,
            "scaler": choice_scaler,
            "coefficients": pairwise_choice_coefficients,
            "l2": float(args.choice_l2),
            "feature_names": list(choice_vectorizer.get_feature_names_out()),
            "layout_ranking_validation": layout_ranking_validation,
        },
        "latency_model": latency_model,
        "classes": list(classifier.classes_),
        "candidate_classes": list(candidate_classifier.classes_),
        "prompt_styles": list(args.prompt_style),
        "feature_names": list(vectorizer.get_feature_names_out()),
        "classifier_kind": args.classifier,
        "source_primitive_ids": sorted(set(
            item["source_primitive_id"]
            for item in examples
            if item.get("source_primitive_id")
        )),
        "ood_detector": {
            "version": "mahalanobis_ledoit_wolf_v1",
            "scaler": deployment_ood_scaler,
            "model": deployment_ood_model,
            "quantile": float(args.ood_quantile),
            "scale_floor": float(args.ood_scale_floor),
            "threshold": deployment_ood_threshold,
        },
    }
    output_path = os.path.abspath(os.path.expanduser(args.output))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(package, output_path)

    metrics = {
        "version": "casper_outcome_surrogate_metrics_v4",
        "examples": len(examples),
        "layouts": len(set(groups)),
        "classes": classes,
        "class_counts": {label: int(np.sum(outcomes == label)) for label in classes},
        "classifier_kind": args.classifier,
        "min_samples_leaf": int(args.min_samples_leaf),
        "grouped_cross_validation": cross_validation,
        "candidate_classes": candidate_classes,
        "candidate_class_counts": {
            label: int(np.sum(predicted_candidates == label))
            for label in candidate_classes
        },
        "candidate_grouped_cross_validation": candidate_cross_validation,
        "conditional_choice": {
            "version": "conditional_logit_v1",
            "examples": len(choice_examples),
            "l2": float(args.choice_l2),
            "training_loss": choice_loss,
            "validation": validation_choice_metrics,
            "grouped_cross_validation": choice_cross_validation,
        },
        "pairwise_choice": {
            "version": "pairwise_logit_v1",
            "examples": len(choice_examples),
            "l2": float(args.choice_l2),
            "training_loss": pairwise_choice_loss,
            "training": pairwise_choice_metrics,
            "layout_ranking_validation": layout_ranking_validation,
        },
        "train_examples": int(len(train_idx)),
        "validation_examples": int(len(val_idx)),
        "train_layouts": len(set(groups[train_idx])),
        "validation_layouts": len(set(groups[val_idx])),
        "validation_accuracy": float(accuracy_score(outcomes[val_idx], predicted)),
        "validation_balanced_accuracy": float(balanced_accuracy_score(outcomes[val_idx], predicted)),
        "validation_candidate_accuracy": float(
            accuracy_score(predicted_candidates[val_idx], predicted_candidate)
        ),
        "validation_candidate_balanced_accuracy": float(
            balanced_accuracy_score(predicted_candidates[val_idx], predicted_candidate)
        ),
        "validation_confusion_matrix_labels": classes,
        "validation_confusion_matrix": confusion_matrix(outcomes[val_idx], predicted, labels=classes).tolist(),
        "validation_latency_mae_sec": float(mean_absolute_error(latencies[val_idx], predicted_latency)),
        "ood_detector": {
            "version": "mahalanobis_ledoit_wolf_v1",
            "quantile": float(args.ood_quantile),
            "scale_floor": float(args.ood_scale_floor),
            "validation_fit_threshold": validation_ood_threshold,
            "train_distance_mean": float(np.mean(train_ood_distances)),
            "train_distance_p95": float(np.quantile(train_ood_distances, 0.95)),
            "train_distance_p99": float(np.quantile(train_ood_distances, 0.99)),
            "train_distance_max": float(np.max(train_ood_distances)),
            "validation_distance_mean": float(np.mean(validation_ood_distances)),
            "validation_distance_p95": float(np.quantile(validation_ood_distances, 0.95)),
            "validation_distance_p99": float(np.quantile(validation_ood_distances, 0.99)),
            "validation_exceedance_rate": float(np.mean(validation_ood_distances > validation_ood_threshold)),
            "deployment_threshold": deployment_ood_threshold,
            "deployment_distance_mean": float(np.mean(deployment_ood_distances)),
            "deployment_distance_p95": float(np.quantile(deployment_ood_distances, 0.95)),
            "deployment_distance_p99": float(np.quantile(deployment_ood_distances, 0.99)),
            "deployment_distance_max": float(np.max(deployment_ood_distances)),
        },
        "runs": diagnostics,
        "model_output": output_path,
    }
    metrics_path = os.path.abspath(os.path.expanduser(args.metrics_output))
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if args.dataset_output:
        dataset_path = os.path.abspath(os.path.expanduser(args.dataset_output))
        os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
        fields = ["outcome", "predicted_candidate_id", "latency_sec", "layout_group", "target_candidate_id", "source_primitive_id", "source_prediction_jsonl", "source_line_no"] + sorted(examples[0]["features"])
        with open(dataset_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in examples:
                row = {key: item[key] for key in fields if key in item}
                row.update(item["features"])
                writer.writerow(row)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
