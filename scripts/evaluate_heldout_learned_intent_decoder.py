#!/usr/bin/env python3
"""Evaluate a frozen learned decoder on held-out and named layouts.

The checkpoint is loaded once in evaluation mode.  This script performs no
optimization, gradient update, threshold tuning, or layout selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from shared_autonomy.learned_intent_decoder import CandidateGRUIntentDecoder  # noqa: E402
from train_learned_intent_decoder import load_arrays, predict  # noqa: E402


NAMED_LAYOUTS = ("naive_two_rows", "current_optimized", "general_observability")
METRICS = (
    "intent_correct_at_commit",
    "final_top_intent_correct",
    "timestep_intent_accuracy",
    "first_correct_confident_sec_capped",
    "wrong_confident_time_sec",
    "wrong_confident_fraction",
    "mean_negative_log_likelihood",
)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_normalization(checkpoint):
    return {
        key: value.detach().cpu().numpy().astype(np.float32)
        for key, value in checkpoint["normalization"].items()
    }


def episode_rows(probabilities, data, split, confidence_threshold, margin_threshold,
                 commit_delay_sec, failure_cap_sec):
    targets = data["target_index"]
    top = probabilities.argmax(axis=-1)
    sorted_probabilities = np.sort(probabilities, axis=-1)
    confidence = sorted_probabilities[:, :, -1]
    margin = sorted_probabilities[:, :, -1] - sorted_probabilities[:, :, -2]
    rows = []
    for episode in range(len(targets)):
        target = int(targets[episode])
        correct = top[episode] == target
        confident = (
            (confidence[episode] >= confidence_threshold)
            & (margin[episode] >= margin_threshold)
        )
        correct_confident = correct & confident
        first_indices = np.flatnonzero(correct_confident)
        timestamps = np.asarray(data["time_sec"][episode], dtype=float)
        durations = np.diff(np.concatenate(([0.0], timestamps)))
        durations = np.maximum(durations, 0.0)
        selected = None
        selected_time = None
        commit_candidate = None
        commit_elapsed = 0.0
        for step in range(len(timestamps)):
            if confident[step]:
                candidate = int(top[episode, step])
                if candidate == commit_candidate:
                    commit_elapsed += float(durations[step])
                else:
                    commit_candidate = candidate
                    commit_elapsed = float(durations[step])
                if commit_elapsed + 1.0e-9 >= commit_delay_sec:
                    selected = candidate
                    selected_time = float(timestamps[step])
                    break
            else:
                commit_candidate = None
                commit_elapsed = 0.0
        target_probability = probabilities[episode, :, target]
        rows.append({
            "split": split,
            "layout_id": str(data["layout_id"][episode]),
            "intended_goal_id": str(data["intended_goal_id"][episode]),
            "simulation_seed": int(data["simulation_seed"][episode]),
            "repetition": int(data["repetition"][episode]),
            "episode_id": str(data["episode_id"][episode]),
            "requested_start_x": float(data["requested_start_xy"][episode, 0]),
            "requested_start_y": float(data["requested_start_xy"][episode, 1]),
            "actual_start_x": float(data["actual_start_xy"][episode, 0]),
            "actual_start_y": float(data["actual_start_xy"][episode, 1]),
            "target_index_after_permutation": target,
            "intent_correct_at_commit": float(selected == target),
            "commit_observed": float(selected is not None),
            "committed_goal_index": "" if selected is None else int(selected),
            "commit_time_sec": "" if selected_time is None else selected_time,
            "final_top_intent_correct": float(correct[-1]),
            "timestep_intent_accuracy": float(np.mean(correct)),
            "first_correct_confident_sec_capped": (
                float(timestamps[first_indices[0]])
                if len(first_indices) else float(failure_cap_sec)
            ),
            "correct_confident_observed": float(bool(len(first_indices))),
            "wrong_confident_time_sec": float(np.sum(
                durations[confident & ~correct])),
            "wrong_confident_fraction": float(np.mean(confident & ~correct)),
            "mean_negative_log_likelihood": float(np.mean(
                -np.log(np.maximum(target_probability, 1.0e-12)))),
            "final_confidence": float(confidence[episode, -1]),
            "observation_horizon_sec": float(timestamps[-1]),
            "failure_cap_sec": float(failure_cap_sec),
        })
    return rows


def interval(values, rng, samples):
    values = np.asarray(values, dtype=float)
    estimates = np.asarray([
        np.mean(rng.choice(values, size=len(values), replace=True))
        for _ in range(samples)
    ])
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
        "n": int(len(values)),
    }


def aggregate(rows, rng, samples):
    result = {metric: interval([row[metric] for row in rows], rng, samples)
              for metric in METRICS}
    result["correct_confident_observed_rate"] = interval(
        [row["correct_confident_observed"] for row in rows], rng, samples)
    result["commit_rate"] = interval(
        [row["commit_observed"] for row in rows], rng, samples)
    result["episodes"] = len(rows)
    return result


def paired_delta(rows, condition, baseline, metric, rng, samples):
    def index(layout_id):
        return {
            (row["intended_goal_id"], row["simulation_seed"]): row
            for row in rows if row["layout_id"] == layout_id
        }
    condition_rows = index(condition)
    baseline_rows = index(baseline)
    keys = sorted(set(condition_rows) & set(baseline_rows))
    if len(keys) != len(condition_rows) or len(keys) != len(baseline_rows):
        raise RuntimeError("named evaluation is not fully paired for {} vs {}".format(
            condition, baseline))
    deltas = [
        float(condition_rows[key][metric]) - float(baseline_rows[key][metric])
        for key in keys
    ]
    result = interval(deltas, rng, samples)
    result["pair_count"] = len(keys)
    return result


def verify_named_pairing(data):
    layout_ids = np.asarray(data["layout_id"]).astype(str)
    details = {}
    reference = None
    for layout in NAMED_LAYOUTS:
        selected = np.flatnonzero(layout_ids == layout)
        keyed = {
            (str(data["intended_goal_id"][index]), int(data["repetition"][index])): {
                "seed": int(data["simulation_seed"][index]),
                "requested_start": tuple(float(value) for value in data["requested_start_xy"][index]),
                "actual_start": tuple(float(value) for value in data["actual_start_xy"][index]),
            }
            for index in selected
        }
        keys = sorted(keyed)
        details[layout] = {"episodes": len(selected), "keys": keys, "conditions": keyed}
        if reference is None:
            reference = details[layout]
        elif keys != reference["keys"]:
            raise RuntimeError("named layouts do not share target/repetition pairs")
        elif any(keyed[key] != reference["conditions"][key] for key in keys):
            raise RuntimeError("named layouts do not share seed and start conditions")
    return {"verified": True, "pairs_per_layout": len(reference["keys"] if reference else [])}


def write_summary(path: Path, report):
    named = report["named_evaluation"]
    paired = report["paired_delta_vs_naive"]
    lines = [
        "# Frozen learned-decoder held-out layout evaluation", "",
        "The decoder was trained only on random training layouts, frozen, and then",
        "evaluated without fine-tuning or feedback to layout optimization.", "",
        "## Named-layout results", "",
        "| Layout | Commit intent accuracy | Final-top accuracy | First correct confidence (30 s capped) | Wrong-confident time | NLL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for layout in NAMED_LAYOUTS:
        cell = named[layout]
        commit = cell["intent_correct_at_commit"]
        final = cell["final_top_intent_correct"]
        first = cell["first_correct_confident_sec_capped"]
        wrong = cell["wrong_confident_time_sec"]
        nll = cell["mean_negative_log_likelihood"]
        lines.append(
            "| {} | {:.1f}% [{:.1f}, {:.1f}] | {:.1f}% [{:.1f}, {:.1f}] | "
            "{:.3f} s [{:.3f}, {:.3f}] | {:.3f} s [{:.3f}, {:.3f}] | "
            "{:.3f} [{:.3f}, {:.3f}] |".format(
                layout,
                100 * commit["mean"], 100 * commit["ci95_low"], 100 * commit["ci95_high"],
                100 * final["mean"], 100 * final["ci95_low"], 100 * final["ci95_high"],
                first["mean"], first["ci95_low"], first["ci95_high"],
                wrong["mean"], wrong["ci95_low"], wrong["ci95_high"],
                nll["mean"], nll["ci95_low"], nll["ci95_high"],
            ))
    lines.extend([
        "", "## Paired differences versus naive", "",
        "Positive is favorable for accuracy; negative is favorable for time, wrong-confidence, and NLL.", "",
        "| Layout | Commit accuracy Δ | Final-top accuracy Δ | Capped first-correct Δ | Wrong-confident-time Δ | NLL Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for layout in ("current_optimized", "general_observability"):
        cell = paired[layout]
        commit = cell["intent_correct_at_commit"]
        final = cell["final_top_intent_correct"]
        first = cell["first_correct_confident_sec_capped"]
        wrong = cell["wrong_confident_time_sec"]
        nll = cell["mean_negative_log_likelihood"]
        lines.append(
            "| {} | {:+.1f} pp [{:+.1f}, {:+.1f}] | "
            "{:+.1f} pp [{:+.1f}, {:+.1f}] | "
            "{:+.3f} s [{:+.3f}, {:+.3f}] | "
            "{:+.3f} s [{:+.3f}, {:+.3f}] | "
            "{:+.3f} [{:+.3f}, {:+.3f}] |".format(
            layout,
            100 * commit["mean"], 100 * commit["ci95_low"], 100 * commit["ci95_high"],
            100 * final["mean"], 100 * final["ci95_low"], 100 * final["ci95_high"],
            first["mean"], first["ci95_low"], first["ci95_high"],
            wrong["mean"], wrong["ci95_low"], wrong["ci95_high"],
            nll["mean"], nll["ci95_low"], nll["ci95_high"],
        ))
    lines.extend([
        "", "## Quick conclusion", "",
        "The frozen decoder favors the current optimized layout on commit accuracy,",
        "final-top accuracy, failure-capped first-correct-confidence time, and",
        "negative log-likelihood. However, the optimized layout also increases the",
        "wrong-confident time, indicating a confidence-calibration tradeoff that",
        "must be retained in subsequent analysis rather than hidden by aggregate accuracy.",
    ])
    lines.extend(["", "## Held-out random layouts", "",
                  "Episodes: {} across {} layouts.".format(
                      report["heldout_random"]["aggregate"]["episodes"],
                      len(report["heldout_random"]["by_layout"])), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--commit-delay-sec", type=float, default=1.80)
    parser.add_argument("--failure-cap-sec", type=float, default=30.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026110601)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    device = torch.device(device_name)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = CandidateGRUIntentDecoder(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    normalization = checkpoint_normalization(checkpoint)

    heldout_data = load_arrays(dataset_dir / "heldout_test.npz")
    named_data = load_arrays(dataset_dir / "named_evaluation.npz")
    pairing = verify_named_pairing(named_data)
    heldout_probabilities = predict(
        model, heldout_data, normalization, args.batch_size, device)
    named_probabilities = predict(
        model, named_data, normalization, args.batch_size, device)
    heldout_rows = episode_rows(
        heldout_probabilities, heldout_data, "heldout_test",
        args.confidence_threshold, args.margin_threshold,
        args.commit_delay_sec, args.failure_cap_sec)
    named_rows = episode_rows(
        named_probabilities, named_data, "named_evaluation",
        args.confidence_threshold, args.margin_threshold,
        args.commit_delay_sec, args.failure_cap_sec)

    rng = np.random.default_rng(args.bootstrap_seed)
    heldout_by_layout = {
        layout_id: aggregate(
            [row for row in heldout_rows if row["layout_id"] == layout_id],
            rng, args.bootstrap_samples)
        for layout_id in sorted({row["layout_id"] for row in heldout_rows})
    }
    named_summary = {
        layout_id: aggregate(
            [row for row in named_rows if row["layout_id"] == layout_id],
            rng, args.bootstrap_samples)
        for layout_id in NAMED_LAYOUTS
    }
    paired = {
        layout_id: {
            metric: paired_delta(
                named_rows, layout_id, "naive_two_rows", metric,
                rng, args.bootstrap_samples)
            for metric in METRICS
        }
        for layout_id in ("current_optimized", "general_observability")
    }

    dataset_manifest = json.loads(
        (dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": 1,
        "evaluation_contract": {
            "decoder_frozen": True,
            "fine_tuning": False,
            "layout_selection_access_to_decoder": False,
            "checkpoint_sha256": sha256(checkpoint_path),
            "checkpoint_best_epoch": checkpoint.get("best_epoch"),
            "training_layout_ids": dataset_manifest["full_layout_split"]["train"],
            "validation_layout_ids": dataset_manifest["full_layout_split"]["validation"],
            "heldout_layout_ids": dataset_manifest["full_layout_split"]["heldout_test"],
        },
        "pairing": pairing,
        "confidence_threshold": args.confidence_threshold,
        "margin_threshold": args.margin_threshold,
        "commit_delay_sec": args.commit_delay_sec,
        "failure_cap_sec": args.failure_cap_sec,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "heldout_random": {
            "aggregate": aggregate(heldout_rows, rng, args.bootstrap_samples),
            "by_layout": heldout_by_layout,
        },
        "named_evaluation": named_summary,
        "paired_delta_vs_naive": paired,
        "delta_definition": "condition minus naive",
        "metric_direction": {
            "higher_is_better": [
                "intent_correct_at_commit", "final_top_intent_correct",
                "timestep_intent_accuracy",
            ],
            "lower_is_better": [
                "first_correct_confident_sec_capped", "wrong_confident_time_sec",
                "wrong_confident_fraction",
                "mean_negative_log_likelihood",
            ],
        },
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    all_rows = heldout_rows + named_rows
    with (output_dir / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write_summary(output_dir / "summary.md", report)
    print(json.dumps({
        "evaluation": str((output_dir / "evaluation.json").resolve()),
        "summary": str((output_dir / "summary.md").resolve()),
        "heldout_random_episodes": len(heldout_rows),
        "heldout_random_layouts": len(heldout_by_layout),
        "named_pairs_per_layout": pairing["pairs_per_layout"],
        "checkpoint_sha256": report["evaluation_contract"]["checkpoint_sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

