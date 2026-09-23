#!/usr/bin/env python3
"""Run a deterministic headless test of the learned-Q Sawyer environment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _package_root():
    return Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--goal-index", type=int, default=0)
    parser.add_argument("--fixed-layout", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(_package_root() / "src"))
    from learned_q import SawyerGoalQEnv

    env = SawyerGoalQEnv(randomize_layout=not args.fixed_layout, seed=args.seed)
    observation, reset_info = env.reset(
        seed=args.seed, options={"goal_index": args.goal_index}
    )
    initial_distance = float(reset_info["goal_distance_m"])
    records = []
    terminated = False
    truncated = False
    for step in range(args.steps):
        direction = observation["goal_relative"].astype(np.float64)
        norm = float(np.linalg.norm(direction))
        action = (
            np.zeros(3, dtype=np.float64)
            if norm <= 1e-12
            else direction / norm * env.max_action_m
        )
        observation, reward, terminated, truncated, info = env.step(action)
        records.append(
            {
                "step": step + 1,
                "distance_m": info["goal_distance_m"],
                "reward": reward,
                "collision": info["collision"],
                "ik_valid": info["ik_valid"],
                "executed_delta_m": float(
                    np.linalg.norm(info["executed_ee_delta_xyz"])
                ),
            }
        )
        if terminated or truncated:
            break
    final_distance = float(records[-1]["distance_m"]) if records else initial_distance
    result = {
        "ok": bool(
            records
            and all(row["ik_valid"] for row in records)
            and final_distance < initial_distance
        ),
        "goal": reset_info,
        "initial_distance_m": initial_distance,
        "final_distance_m": final_distance,
        "distance_reduction_m": initial_distance - final_distance,
        "steps": len(records),
        "terminated": terminated,
        "truncated": truncated,
        "records": records,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    env.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
