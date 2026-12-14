#!/usr/bin/env python3
"""Run the small Bayesian LLM-user pilot across stratified layouts."""

import argparse
import concurrent.futures
import json
import os
import sys
import threading

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from compare_headless_sa_layouts import make_config
from run_llm_sa_closed_loop_pilot import LLMJoystickUser
from shared_autonomy.headless_virtual_user_sim import legacy_layout_to_headless, simulate_episode


LAYOUTS = (
    ("optimized", os.path.join(PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"),
     "optimized_positions"),
    ("worst_random", os.path.join(PROJECT_ROOT, "results", "random_layouts_7cm_v1",
                                  "random_layout_011.json"), "initial_positions"),
    ("median_random", os.path.join(PROJECT_ROOT, "results", "random_layouts_7cm_v1",
                                   "random_layout_016.json"), "initial_positions"),
    ("best_random", os.path.join(PROJECT_ROOT, "results", "random_layouts_7cm_v1",
                                 "random_layout_008.json"), "initial_positions"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="openai")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261320)
    parser.add_argument("--noise-profile", choices=("low", "realistic", "high"), default="realistic")
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_layout_pilot_v1"))
    args = parser.parse_args()
    os.makedirs(os.path.join(args.output_dir, "episodes"), exist_ok=True)

    specs = []
    for layout_index, (label, path, position_key) in enumerate(LAYOUTS):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        ids = [str(value) for value in payload["candidate_ids"]]
        for target_index, target_id in enumerate(ids):
            for repetition in range(args.repetitions):
                seed = args.seed + layout_index * 100000 + target_index * 1000 + repetition
                specs.append((label, path, position_key, target_id, repetition, seed))

    lock = threading.Lock()
    progress = {"done": 0}

    def run(spec):
        label, path, position_key, target_id, repetition, seed = spec
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            layout = legacy_layout_to_headless(payload, position_key)
            ids = [str(item["id"]) for item in layout["objects"]]
            true_index = ids.index(target_id)
            target_name = str(layout["objects"][true_index].get("name") or target_id)
            config = make_config(args.noise_profile)
            user = LLMJoystickUser(args.provider, args, config, target_id, target_name, seed=seed)
            result = simulate_episode(layout, true_index, "bayesian", seed, config, user=user)
            row = {
                "layout_label": label, "layout": os.path.abspath(path),
                "position_key": position_key, "target_id": target_id,
                "target_name": target_name, "repetition": repetition, "seed": seed,
                "provider": args.provider, "model": args.model,
                "noise_profile": args.noise_profile, "status": "ok",
                "llm_decision_count": len(user.history), "llm_decisions": user.history,
                "motor_noise": {"direction_bias_rad": user.direction_bias,
                                "speed_scale": user.speed_scale,
                                "reaction_delay_sec": user.reaction_delay},
                "result": result,
            }
        except Exception as exc:
            row = {
                "layout_label": label, "layout": os.path.abspath(path),
                "position_key": position_key, "target_id": target_id,
                "repetition": repetition, "seed": seed, "status": "error",
                "error": "{}: {}".format(type(exc).__name__, exc),
            }
        filename = "{}_target_{}_rep_{:02d}.json".format(label, target_id, repetition)
        with open(os.path.join(args.output_dir, "episodes", filename), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=2, sort_keys=True)
        with lock:
            progress["done"] += 1
            print("[{}/{}] {} target={} rep={} status={}".format(
                progress["done"], len(specs), label, target_id, repetition, row["status"]), flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        rows = list(executor.map(run, specs))

    aggregate = {}
    for label, _, _ in LAYOUTS:
        selected = [row for row in rows if row["layout_label"] == label and row["status"] == "ok"]
        aggregate[label] = {
            "episodes": len(selected),
            "api_errors": sum(row["layout_label"] == label and row["status"] != "ok" for row in rows),
            "grasp_success_rate": float(np.mean([row["result"]["grasp_success"] for row in selected])) if selected else None,
            "correct_commit_rate": float(np.mean([row["result"]["intent_correct"] for row in selected])) if selected else None,
            "wrong_commit_rate": float(np.mean([not row["result"]["intent_correct"] for row in selected])) if selected else None,
            "mean_completion_time_sec": float(np.mean([row["result"]["completion_time_sec"] for row in selected])) if selected else None,
            "mean_llm_decisions": float(np.mean([row["llm_decision_count"] for row in selected])) if selected else None,
        }
    report = {
        "schema_version": 1, "design": "Bayesian SA; 4 layouts; 7 targets; independent reproducible seeds; realistic motor noise",
        "provider": args.provider, "model": args.model, "repetitions": args.repetitions,
        "noise_profile": args.noise_profile, "seed": args.seed,
        "planned_episodes": len(specs), "completed_episodes": sum(r["status"] == "ok" for r in rows),
        "failed_episodes": sum(r["status"] != "ok" for r in rows),
        "aggregate": aggregate, "episodes": rows,
    }
    output = os.path.join(args.output_dir, "summary.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"aggregate": aggregate, "output": os.path.abspath(output)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
