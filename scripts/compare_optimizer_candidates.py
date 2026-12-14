#!/usr/bin/env python3
"""Paired comparison of two standardized workspace-simulation reports."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def commit_time(episode, censor_sec=30.0):
    for sample in episode["trajectory"]:
        if sample.get("selected_index") is not None:
            return float(sample["time_sec"])
    return float(censor_sec)


def failure_class(episode):
    if episode["task_success"]:
        return "success"
    if episode.get("timeout"):
        return "timeout"
    if not episode.get("intent_correct", False):
        return "wrong_commit"
    return "other_failure"


def episode_key(episode):
    return (
        str(episode["algorithm"]),
        int(episode["repetition"]),
        int(episode["target_id"]),
    )


def summarize(episodes):
    return {
        "episodes": len(episodes),
        "task_success_rate": float(np.mean([e["task_success"] for e in episodes])),
        "mean_completion_time_sec": float(np.mean([
            e["completion_time_sec"] for e in episodes])),
        "mean_commit_time_capped_sec": float(np.mean([
            commit_time(e) for e in episodes])),
        "mean_wrong_confident_time_sec": float(np.mean([
            e["wrong_confident_time_sec"] for e in episodes])),
        "failure_counts": dict(Counter(failure_class(e) for e in episodes)),
    }


def percentile_interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--condition", default="optimized")
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    def load(path):
        with open(path, encoding="utf-8") as handle:
            return [
                row for row in json.load(handle)["episodes"]
                if row["condition"] == args.condition
            ]

    baseline_rows = load(args.baseline)
    candidate_rows = load(args.candidate)
    baseline = {episode_key(row): row for row in baseline_rows}
    candidate = {episode_key(row): row for row in candidate_rows}
    if set(baseline) != set(candidate):
        raise RuntimeError("reports do not contain identical paired episode keys")

    rng = np.random.default_rng(args.seed)
    report = {
        "schema_version": 1,
        "comparison_role": "development/tuning; requires held-out confirmation",
        "condition": args.condition,
        "baseline": str(Path(args.baseline).resolve()),
        "candidate": str(Path(args.candidate).resolve()),
        "algorithms": {},
    }
    for algorithm in sorted({key[0] for key in baseline}):
        keys = sorted(key for key in baseline if key[0] == algorithm)
        old = [baseline[key] for key in keys]
        new = [candidate[key] for key in keys]
        success_delta = np.asarray([
            float(candidate[key]["task_success"])
            - float(baseline[key]["task_success"]) for key in keys
        ])
        time_delta = np.asarray([
            float(candidate[key]["completion_time_sec"])
            - float(baseline[key]["completion_time_sec"]) for key in keys
        ])
        commit_delta = np.asarray([
            commit_time(candidate[key]) - commit_time(baseline[key]) for key in keys
        ])
        wrong_delta = np.asarray([
            float(candidate[key]["wrong_confident_time_sec"])
            - float(baseline[key]["wrong_confident_time_sec"]) for key in keys
        ])
        sampled = rng.integers(0, len(keys), size=(args.bootstrap_samples, len(keys)))
        per_target = {}
        for target_id in sorted({key[2] for key in keys}):
            target_keys = [key for key in keys if key[2] == target_id]
            per_target[str(target_id)] = {
                "target_name": baseline[target_keys[0]]["target_name"],
                "baseline_successes": int(sum(
                    baseline[key]["task_success"] for key in target_keys)),
                "candidate_successes": int(sum(
                    candidate[key]["task_success"] for key in target_keys)),
                "baseline_mean_completion_time_sec": float(np.mean([
                    baseline[key]["completion_time_sec"] for key in target_keys])),
                "candidate_mean_completion_time_sec": float(np.mean([
                    candidate[key]["completion_time_sec"] for key in target_keys])),
                "candidate_failures": [
                    {
                        "repetition": int(candidate[key]["repetition"]),
                        "selected_index": candidate[key]["selected_index"],
                        "failure_class": failure_class(candidate[key]),
                    }
                    for key in target_keys if not candidate[key]["task_success"]
                ],
            }
        report["algorithms"][algorithm] = {
            "baseline_summary": summarize(old),
            "candidate_summary": summarize(new),
            "paired_effects_candidate_minus_baseline": {
                "task_success_rate": float(np.mean(success_delta)),
                "task_success_rate_bootstrap_ci95": percentile_interval(
                    np.mean(success_delta[sampled], axis=1)),
                "completion_time_sec": float(np.mean(time_delta)),
                "completion_time_sec_bootstrap_ci95": percentile_interval(
                    np.mean(time_delta[sampled], axis=1)),
                "commit_time_capped_sec": float(np.mean(commit_delta)),
                "wrong_confident_time_sec": float(np.mean(wrong_delta)),
            },
            "per_target": per_target,
        }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"output": str(output), "algorithms": report["algorithms"]}, indent=2))


if __name__ == "__main__":
    main()
