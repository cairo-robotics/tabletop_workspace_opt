#!/usr/bin/env python3
"""Paired baseline-vs-optimized headless shared-autonomy experiment."""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from shared_autonomy.headless_virtual_user_sim import (
    POLICIES, SimConfig, config_dict, legacy_layout_to_headless,
    load_templates, simulate_episode,
)


METRICS = (
    "grasp_success", "completed", "intent_correct", "completion_time_sec",
    "first_correct_confident_sec", "joystick_effort", "mean_control_conflict_deg",
    "wrong_confident_steps", "wrong_object_collision",
)


def mean(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def aggregate(rows):
    return {"episodes": len(rows), **{"mean_" + key: mean(rows, key) for key in METRICS}}


def make_config(profile):
    config = SimConfig()
    if profile == "replay":
        config.user_direction_noise_rad = 0.0
        config.user_direction_bias_sigma_rad = 0.0
        config.user_noise_correlation = 0.0
        config.user_speed_cv = 0.0
        config.reaction_delay_mean_sec = 0.0
        config.reaction_delay_sigma_sec = 0.0
        config.pause_probability_per_sec = 0.0
        config.pause_duration_mean_sec = 0.0
        config.pause_duration_sigma_sec = 0.0
        config.lapse_probability = 0.0
        return config
    if profile == "llm_direct":
        config.user_direction_noise_rad = 0.0
        config.user_direction_bias_sigma_rad = 0.0
        config.user_noise_correlation = 0.0
        config.user_speed_cv = 0.0
        config.reaction_delay_mean_sec = 0.0
        config.reaction_delay_sigma_sec = 0.0
        config.pause_probability_per_sec = 0.0
        config.pause_duration_mean_sec = 0.0
        config.pause_duration_sigma_sec = 0.0
        config.lapse_probability = 0.0
        config.pregrasp_error_sigma_m = 0.012
        config.placement_error_sigma_m = 0.008
        config.placement_error_max_m = 0.020
        config.start_error_sigma_m = 0.006
        return config
    if profile == "nominal":
        return config
    if profile == "low":
        config.user_direction_noise_rad = 0.10
        config.user_direction_bias_sigma_rad = 0.05
        config.user_noise_correlation = 0.75
        config.user_speed_cv = 0.12
        config.reaction_delay_mean_sec = 0.30
        config.reaction_delay_sigma_sec = 0.12
        config.pause_probability_per_sec = 0.06
        config.pause_duration_mean_sec = 0.25
        config.pause_duration_sigma_sec = 0.10
        config.lapse_probability = 0.0025
        config.pregrasp_error_sigma_m = 0.006
        config.placement_error_sigma_m = 0.004
        config.placement_error_max_m = 0.010
        config.start_error_sigma_m = 0.003
        return config
    if profile in ("realistic", "real_user"):
        config.user_direction_noise_rad = 0.20
        config.user_direction_bias_sigma_rad = 0.10
        config.user_noise_correlation = 0.85
        config.user_speed_cv = 0.22
        config.reaction_delay_mean_sec = 0.45
        config.reaction_delay_sigma_sec = 0.18
        config.pause_probability_per_sec = 0.12
        config.pause_duration_mean_sec = 0.35
        config.pause_duration_sigma_sec = 0.15
        config.lapse_probability = 0.005
        config.pregrasp_error_sigma_m = 0.012
        config.placement_error_sigma_m = 0.008
        config.placement_error_max_m = 0.020
        config.start_error_sigma_m = 0.006
        return config
    if profile in ("high", "stress"):
        config.user_direction_noise_rad = 0.30
        config.user_direction_bias_sigma_rad = 0.16
        config.user_noise_correlation = 0.90
        config.user_speed_cv = 0.30
        config.reaction_delay_mean_sec = 0.60
        config.reaction_delay_sigma_sec = 0.25
        config.pause_probability_per_sec = 0.20
        config.pause_duration_mean_sec = 0.50
        config.pause_duration_sigma_sec = 0.20
        config.lapse_probability = 0.010
        config.pregrasp_error_sigma_m = 0.016
        config.placement_error_sigma_m = 0.012
        config.placement_error_max_m = 0.030
        config.start_error_sigma_m = 0.010
        return config
    raise ValueError("unknown noise profile {}".format(profile))


def bootstrap_interval(values, rng, samples=5000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0}
    if len(values) == 1 or samples <= 0:
        value = float(np.mean(values))
        return {"mean": value, "ci95_low": value, "ci95_high": value, "n": len(values)}
    means = np.empty(int(samples), dtype=float)
    for index in range(int(samples)):
        means[index] = float(np.mean(rng.choice(values, size=len(values), replace=True)))
    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "n": int(len(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-json", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_practical_yishiuan_metric.json"))
    parser.add_argument("--baseline-key", default="initial_positions")
    parser.add_argument("--optimized-key", default="optimized_positions")
    parser.add_argument("--trajectory-library", default=os.path.join(
        PROJECT_ROOT, "results", "real_trial_audit", "trajectory_library.jsonl"))
    parser.add_argument("--episodes-per-goal", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--noise-profile",
                        choices=("nominal", "low", "realistic", "high", "real_user", "stress", "replay", "llm_direct"),
                        default="nominal")
    parser.add_argument("--policies", default=",".join(POLICIES),
                        help="Comma-separated subset of manual,bayesian,pomdp.")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--template-direction-weight", type=float, default=0.25)
    parser.add_argument("--template-perturb-scale", type=float, default=0.0)
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "baseline_vs_optimized"))
    args = parser.parse_args()
    policies = [value.strip() for value in args.policies.split(",") if value.strip()]
    unknown = sorted(set(policies) - set(POLICIES))
    if not policies or unknown:
        raise RuntimeError("invalid --policies: {}".format(unknown or policies))
    with open(args.layout_json, encoding="utf-8") as handle:
        payload = json.load(handle)
    layouts = {
        "baseline": legacy_layout_to_headless(payload, args.baseline_key),
        "optimized": legacy_layout_to_headless(payload, args.optimized_key),
    }
    if [item["id"] for item in layouts["baseline"]["objects"]] != [
        item["id"] for item in layouts["optimized"]["objects"]
    ]:
        raise RuntimeError("baseline and optimized candidate order differs")
    templates = load_templates(args.trajectory_library)
    config = make_config(args.noise_profile)
    config.template_direction_weight = args.template_direction_weight
    config.template_perturb_scale = args.template_perturb_scale
    template_rng = np.random.default_rng(args.seed)
    results = []
    os.makedirs(args.output_dir, exist_ok=True)
    for true_index, obj in enumerate(layouts["baseline"]["objects"]):
        for trial in range(args.episodes_per_goal):
            episode_seed = int(args.seed + true_index * 100000 + trial)
            matching_indices = [index for index, template in enumerate(templates)
                                if str(template.get("goal_candidate_id") or "") == str(obj["id"])]
            pool = matching_indices if matching_indices else list(range(len(templates)))
            template_index = int(template_rng.choice(pool)) if pool else -1
            template = templates[template_index] if template_index >= 0 else None
            pair_id = "{}-{:04d}".format(obj["id"], trial)
            for layout_name, layout in layouts.items():
                for policy in policies:
                    outcome = simulate_episode(layout, true_index, policy, episode_seed, config, template)
                    outcome.pop("log")
                    outcome.update({
                        "pair_id": pair_id, "layout": layout_name,
                        "template_index": template_index,
                    })
                    results.append(outcome)

    summary = {}
    per_goal = {}
    for layout_name in layouts:
        summary[layout_name] = {}
        per_goal[layout_name] = {}
        for policy in policies:
            selected = [row for row in results if row["layout"] == layout_name and row["policy"] == policy]
            summary[layout_name][policy] = aggregate(selected)
            per_goal[layout_name][policy] = {
                goal["id"]: aggregate([row for row in selected if row["true_goal"] == goal["id"]])
                for goal in layouts[layout_name]["objects"]
            }
    paired_delta = {}
    index = {(row["pair_id"], row["layout"], row["policy"]): row for row in results}
    paired_statistics = {}
    bootstrap_rng = np.random.default_rng(args.seed + 9173)
    for policy in policies:
        paired_delta[policy] = {}
        paired_statistics[policy] = {}
        for metric in METRICS:
            differences = []
            for pair_id in {row["pair_id"] for row in results}:
                baseline = index[(pair_id, "baseline", policy)].get(metric)
                optimized = index[(pair_id, "optimized", policy)].get(metric)
                if baseline is not None and optimized is not None:
                    # Positive means optimized improved for costs; success metrics are handled below.
                    if metric in ("grasp_success", "completed", "intent_correct"):
                        differences.append(float(optimized) - float(baseline))
                    else:
                        differences.append(float(baseline) - float(optimized))
            paired_delta[policy][metric] = float(np.mean(differences)) if differences else None
            paired_statistics[policy][metric] = bootstrap_interval(
                differences, bootstrap_rng, args.bootstrap_samples)

    csv_path = os.path.join(args.output_dir, "episodes.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = {
        "schema_version": 1,
        "source_layout": os.path.abspath(args.layout_json),
        "baseline_key": args.baseline_key,
        "optimized_key": args.optimized_key,
        "seed": args.seed,
        "noise_profile": args.noise_profile,
        "episodes_per_goal": args.episodes_per_goal,
        "policies": policies,
        "bootstrap_samples": args.bootstrap_samples,
        "templates_available": len(templates),
        "config": config_dict(config),
        "summary": summary,
        "per_goal": per_goal,
        "paired_improvement_optimized_over_baseline": paired_delta,
        "paired_bootstrap_optimized_over_baseline": paired_statistics,
    }
    report_path = os.path.join(args.output_dir, "comparison.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"summary": summary, "paired_improvement": paired_delta,
                      "report": os.path.abspath(report_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
