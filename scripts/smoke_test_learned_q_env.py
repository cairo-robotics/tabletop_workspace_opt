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
    parser.add_argument("--scene-config")
    parser.add_argument("--scene-xml")
    parser.add_argument("--objects", default="block1,block2,block3")
    parser.add_argument(
        "--workspace-bounds",
        nargs=4,
        type=float,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        default=(0.52, 0.80, -0.22, 0.22),
    )
    args = parser.parse_args()

    sys.path.insert(0, str(_package_root() / "src"))
    from learned_q import SawyerGoalQEnv

    object_names = tuple(
        value.strip() for value in args.objects.split(",") if value.strip()
    )
    bounds = (
        (args.workspace_bounds[0], args.workspace_bounds[1]),
        (args.workspace_bounds[2], args.workspace_bounds[3]),
    )
    scene_xml = args.scene_xml
    min_separation = 0.025
    if args.scene_config:
        sys.path.insert(0, str(_package_root() / "scripts"))
        from generate_mujoco_scene import generate, load_scene_config

        specification = load_scene_config(args.scene_config)
        scene_xml, _ = generate(args.scene_config)
        object_names = specification["object_names"]
        bounds = specification["workspace_bounds"]
        min_separation = specification["min_object_separation_m"]
    env = SawyerGoalQEnv(
        scene_xml=scene_xml,
        object_names=object_names,
        randomize_layout=not args.fixed_layout,
        workspace_bounds=bounds,
        min_object_separation_m=min_separation,
        seed=args.seed,
    )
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
