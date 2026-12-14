#!/usr/bin/env python3
"""Run paired manual/Bayesian/POMDP headless virtual-user episodes."""

import argparse
import csv
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from shared_autonomy.headless_virtual_user_sim import (
    DEFAULT_LAYOUT, POLICIES, SimConfig, config_dict, load_templates,
    simulate_episode, validate_layout,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-json", default="")
    parser.add_argument("--trajectory-library", default=os.path.join(
        PROJECT_ROOT, "results", "real_trial_audit", "trajectory_library.jsonl"))
    parser.add_argument("--episodes-per-goal", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "results", "headless_sa"))
    args = parser.parse_args()
    layout = DEFAULT_LAYOUT
    if args.layout_json:
        with open(args.layout_json, encoding="utf-8") as handle:
            layout = json.load(handle)
    validate_layout(layout)
    templates = load_templates(args.trajectory_library) if os.path.exists(args.trajectory_library) else []
    config = SimConfig()
    rng = np.random.default_rng(args.seed)
    results = []
    os.makedirs(args.output_dir, exist_ok=True)
    steps_path = os.path.join(args.output_dir, "steps.jsonl")
    with open(steps_path, "w", encoding="utf-8") as step_handle:
        for true_index, obj in enumerate(layout["objects"]):
            for trial in range(args.episodes_per_goal):
                episode_seed = int(args.seed + true_index * 100000 + trial)
                template_index = int(rng.integers(len(templates))) if templates else -1
                template = templates[template_index] if template_index >= 0 else None
                episode_id = "{}-{:04d}".format(obj["id"], trial)
                for policy in POLICIES:
                    outcome = simulate_episode(layout, true_index, policy, episode_seed, config, template)
                    for step in outcome.pop("log"):
                        step_handle.write(json.dumps({"episode_id": episode_id, "policy": policy, **step}) + "\n")
                    outcome.update({"episode_id": episode_id, "template_index": template_index})
                    results.append(outcome)
    summary = {}
    for policy in POLICIES:
        rows = [row for row in results if row["policy"] == policy]
        summary[policy] = {
            "episodes": len(rows),
            "grasp_success_rate": float(np.mean([row["grasp_success"] for row in rows])),
            "intent_accuracy": float(np.mean([row["intent_correct"] for row in rows])),
            "mean_completion_time_sec": float(np.mean([row["completion_time_sec"] for row in rows])),
            "mean_joystick_effort": float(np.mean([row["joystick_effort"] for row in rows])),
            "mean_control_conflict_deg": float(np.mean([row["mean_control_conflict_deg"] for row in rows])),
            "mean_wrong_confident_steps": float(np.mean([row["wrong_confident_steps"] for row in rows])),
        }
    with open(os.path.join(args.output_dir, "episodes.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "layout": layout, "config": config_dict(config),
                   "templates_available": len(templates), "summary": summary}, handle, indent=2)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("outputs={}".format(os.path.abspath(args.output_dir)))


if __name__ == "__main__":
    main()
