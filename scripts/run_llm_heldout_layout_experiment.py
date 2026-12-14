#!/usr/bin/env python3
"""Run paired optimized-vs-held-out-random LLM joystick experiments."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=os.path.join(
        PROJECT_ROOT, "results", "heldout_random_layouts_7cm_v1", "manifest.json"))
    parser.add_argument("--optimized-layout", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="openai")
    parser.add_argument("--policy", choices=("bayesian", "pomdp"), default="bayesian",
                        help="Shared-autonomy policy; pomdp uses the headless QMDP action selector.")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-layouts", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026102101)
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_heldout_layout_experiment_v1"))
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    random_items = manifest["layouts"][:args.max_layouts] if args.max_layouts > 0 else manifest["layouts"]
    manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
    with open(args.optimized_layout, encoding="utf-8") as handle:
        optimized_payload = json.load(handle)
    target_ids = [str(value) for value in optimized_payload["candidate_ids"]]
    optimized = legacy_layout_to_headless(optimized_payload, "optimized_positions")
    random_layouts = {}
    for item in random_items:
        path = os.path.join(manifest_dir, item["file"])
        with open(path, encoding="utf-8") as handle:
            random_layouts[item["layout_id"]] = (
                path, legacy_layout_to_headless(json.load(handle), "initial_positions"))

    episode_dir = os.path.join(args.output_dir, "episodes")
    os.makedirs(episode_dir, exist_ok=True)
    specs = []
    for pair_index, item in enumerate(random_items):
        pair_id = item["layout_id"]
        for target_index, target_id in enumerate(target_ids):
            for repetition in range(args.repetitions):
                # Exactly the same seed is used for optimized and its paired random episode.
                seed = args.seed + pair_index * 100000 + target_index * 1000 + repetition
                for condition in ("optimized", "random"):
                    specs.append((pair_id, condition, target_id, target_index, repetition, seed))

    lock = threading.Lock()
    progress = {"done": 0, "cached": 0}

    def episode_path(spec):
        pair_id, condition, target_id, _, repetition, _ = spec
        return os.path.join(episode_dir, "{}_{}_target_{}_rep_{:02d}.json".format(
            pair_id, condition, target_id, repetition))

    def run(spec):
        pair_id, condition, target_id, target_index, repetition, seed = spec
        output = episode_path(spec)
        if os.path.exists(output):
            try:
                with open(output, encoding="utf-8") as handle:
                    existing = json.load(handle)
                if existing.get("status") == "ok":
                    with lock:
                        progress["done"] += 1
                        progress["cached"] += 1
                    return existing
            except (OSError, ValueError):
                pass
        layout_path, layout = ((args.optimized_layout, optimized) if condition == "optimized"
                               else random_layouts[pair_id])
        try:
            target_name = str(layout["objects"][target_index].get("name") or target_id)
            config = make_config("llm_direct")
            user = LLMJoystickUser(args.provider, args, config, target_id, target_name, seed=seed)
            result = simulate_episode(layout, target_index, args.policy, seed, config, user=user)
            row = {
                "pair_id": pair_id, "condition": condition, "layout": os.path.abspath(layout_path),
                "target_id": target_id, "target_name": target_name,
                "repetition": repetition, "seed": seed, "provider": args.provider,
                "model": args.model, "noise_profile": "llm_direct", "status": "ok",
                "policy": args.policy,
                "llm_decision_count": len(user.history), "llm_decisions": user.history,
                "result": result,
            }
        except Exception as exc:
            row = {
                "pair_id": pair_id, "condition": condition, "layout": os.path.abspath(layout_path),
                "target_id": target_id, "repetition": repetition, "seed": seed,
                "status": "error", "error": "{}: {}".format(type(exc).__name__, exc),
            }
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=2, sort_keys=True)
        with lock:
            progress["done"] += 1
            print("[{}/{}] pair={} {} target={} rep={} status={}".format(
                progress["done"], len(specs), pair_id, condition, target_id,
                repetition, row["status"]), flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        rows = list(executor.map(run, specs))

    aggregate = {}
    for condition in ("optimized", "random"):
        selected = [row for row in rows if row["condition"] == condition and row["status"] == "ok"]
        aggregate[condition] = {
            "episodes": len(selected),
            "grasp_success_rate": float(np.mean([r["result"]["grasp_success"] for r in selected])),
            "correct_commit_rate": float(np.mean([r["result"]["intent_correct"] for r in selected])),
            "mean_completion_time_sec": float(np.mean([r["result"]["completion_time_sec"] for r in selected])),
            "mean_llm_decisions": float(np.mean([r["llm_decision_count"] for r in selected])),
        }
    by_random_layout = {}
    for item in random_items:
        pair_id = item["layout_id"]
        by_random_layout[pair_id] = {}
        for condition in ("optimized", "random"):
            selected = [r for r in rows if r["pair_id"] == pair_id and r["condition"] == condition
                        and r["status"] == "ok"]
            by_random_layout[pair_id][condition] = {
                "episodes": len(selected),
                "grasp_success_rate": float(np.mean([r["result"]["grasp_success"] for r in selected])),
            }
    report = {
        "schema_version": 1,
        "design": "{} SA; optimized vs {} held-out random layouts; paired environment seeds; LLM-direct".format(
            "POMDP+QMDP" if args.policy == "pomdp" else "Bayesian", len(random_items)),
        "manifest": os.path.abspath(args.manifest), "manifest_seed": manifest["seed"],
        "provider": args.provider, "model": args.model, "policy": args.policy,
        "repetitions": args.repetitions,
        "experiment_seed": args.seed, "random_layout_count": len(random_items),
        "planned_episodes": len(specs), "completed_episodes": sum(r["status"] == "ok" for r in rows),
        "failed_episodes": sum(r["status"] != "ok" for r in rows), "cached_episodes": progress["cached"],
        "aggregate": aggregate, "by_random_layout": by_random_layout, "episodes": rows,
    }
    output = os.path.join(args.output_dir, "summary.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"aggregate": aggregate, "failed_episodes": report["failed_episodes"],
                      "output": os.path.abspath(output)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
