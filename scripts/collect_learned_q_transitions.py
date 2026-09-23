#!/usr/bin/env python3
"""Collect goal-conditioned Sawyer transitions from the MuJoCo environment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _package_root():
    return Path(__file__).resolve().parents[1]


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm <= 1e-12 else vector / norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--teacher-probability", type=float, default=0.65)
    parser.add_argument("--zero-action-probability", type=float, default=0.05)
    parser.add_argument("--teacher-noise-std", type=float, default=0.20)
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
    parser.add_argument(
        "--output", default="results/learned_q/sawyer_transitions.npz"
    )
    args = parser.parse_args()
    if args.transitions <= 0:
        parser.error("--transitions must be positive")

    sys.path.insert(0, str(_package_root() / "src"))
    from learned_q import SawyerGoalQEnv
    from learned_q.model import flatten_observation, state_schema

    rng = np.random.default_rng(args.seed)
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
        workspace_bounds=bounds,
        min_object_separation_m=min_separation,
        seed=args.seed,
    )
    states = []
    actions = []
    costs = []
    next_states = []
    dones = []
    episode_ids = []
    policy_modes = []
    episode_id = 0
    collision_count = 0
    ik_failure_count = 0
    success_count = 0

    while len(states) < args.transitions:
        observation, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        while len(states) < args.transitions:
            state = flatten_observation(observation)
            sample = float(rng.random())
            if sample < args.zero_action_probability:
                action = np.zeros(3, dtype=np.float64)
                policy_mode = 0
            elif sample < args.zero_action_probability + args.teacher_probability:
                direction = _unit(observation["goal_relative"].astype(np.float64))
                noisy = direction + rng.normal(0.0, args.teacher_noise_std, size=3)
                action = _unit(noisy) * env.max_action_m
                policy_mode = 1
            else:
                action = _unit(rng.normal(size=3)) * env.max_action_m
                policy_mode = 2

            next_observation, _, terminated, truncated, info = env.step(action)
            states.append(state)
            actions.append(np.asarray(action, dtype=np.float32))
            costs.append(float(info["cost"]))
            next_states.append(flatten_observation(next_observation))
            done = bool(terminated or truncated)
            dones.append(done)
            episode_ids.append(episode_id)
            policy_modes.append(policy_mode)
            collision_count += int(info["collision"])
            ik_failure_count += int(not info["ik_valid"])
            observation = next_observation
            if done:
                success_count += int(terminated)
                break
        episode_id += 1

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": "sawyer_goal_q_transitions_v1",
        "seed": args.seed,
        "transitions": len(states),
        "episodes": episode_id,
        "successful_episodes": success_count,
        "teacher_probability": args.teacher_probability,
        "zero_action_probability": args.zero_action_probability,
        "teacher_noise_std": args.teacher_noise_std,
        "max_action_m": env.max_action_m,
        "max_objects": env.max_objects,
        "scene_xml": str(env.scene_xml),
        "object_names": list(env.object_names),
        "workspace_bounds": env.workspace_bounds.tolist(),
        "state_schema": state_schema(env.max_objects),
        "policy_modes": {"0": "zero", "1": "noisy_goal_teacher", "2": "random"},
    }
    np.savez_compressed(
        output,
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        costs=np.asarray(costs, dtype=np.float32),
        next_states=np.asarray(next_states, dtype=np.float32),
        dones=np.asarray(dones, dtype=np.float32),
        episode_ids=np.asarray(episode_ids, dtype=np.int32),
        policy_modes=np.asarray(policy_modes, dtype=np.int8),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    result = dict(metadata)
    result.update(
        {
            "output": str(output),
            "collision_transitions": collision_count,
            "ik_failure_transitions": ik_failure_count,
            "mean_cost": float(np.mean(costs)),
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
