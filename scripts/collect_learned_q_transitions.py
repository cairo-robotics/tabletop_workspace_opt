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


def _sample_episode_policy(rng, probabilities):
    sample = float(rng.random())
    cumulative = 0.0
    for mode, probability in probabilities:
        cumulative += probability
        if sample < cumulative:
            return mode
    return 2


def _obstacle_action(observation, goal_index, obstacle_index, max_action_m, rng):
    objects = observation["objects_relative"]
    mask = observation["object_mask"] > 0.5
    valid = [
        index
        for index in range(len(mask))
        if mask[index] and index != goal_index
    ]
    if not valid:
        return _unit(rng.normal(size=3)) * max_action_m, None
    if obstacle_index not in valid:
        obstacle_index = int(rng.choice(valid))
    direction = objects[obstacle_index, :3].astype(np.float64)
    direction += rng.normal(0.0, 0.03, size=3)
    return _unit(direction) * max_action_m, obstacle_index


def _boundary_action(observation, boundary_target, max_action_m):
    direction = boundary_target - observation["ee_position"].astype(np.float64)
    return _unit(direction) * max_action_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--teacher-probability", type=float, default=0.60)
    parser.add_argument("--obstacle-probability", type=float, default=0.15)
    parser.add_argument("--boundary-probability", type=float, default=0.10)
    parser.add_argument("--zero-action-probability", type=float, default=0.05)
    parser.add_argument("--teacher-noise-std", type=float, default=0.20)
    parser.add_argument("--max-consecutive-unsafe", type=int, default=3)
    parser.add_argument("--plate-start-probability", type=float, default=0.50)
    parser.add_argument("--home-start-probability", type=float, default=0.20)
    parser.add_argument("--object-start-probability", type=float, default=0.20)
    parser.add_argument("--random-start-probability", type=float, default=0.10)
    parser.add_argument("--plate-start-hover-m", type=float, default=0.12)
    parser.add_argument("--random-start-steps", type=int, default=8)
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
    if args.max_consecutive_unsafe <= 0:
        parser.error("--max-consecutive-unsafe must be positive")
    configured_probability = (
        args.teacher_probability
        + args.obstacle_probability
        + args.boundary_probability
    )
    if min(
        args.teacher_probability,
        args.obstacle_probability,
        args.boundary_probability,
        args.zero_action_probability,
    ) < 0.0 or configured_probability > 1.0:
        parser.error(
            "episode policy probabilities must be non-negative and sum to at most 1"
        )
    if args.zero_action_probability > 1.0:
        parser.error("--zero-action-probability must be at most 1")
    start_probabilities = (
        args.plate_start_probability,
        args.home_start_probability,
        args.object_start_probability,
        args.random_start_probability,
    )
    if min(start_probabilities) < 0.0 or not np.isclose(
        sum(start_probabilities), 1.0
    ):
        parser.error("start profile probabilities must be non-negative and sum to 1")
    if args.random_start_steps < 0:
        parser.error("--random-start-steps must be non-negative")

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
    start_profiles = []
    episode_id = 0
    collision_count = 0
    ik_failure_count = 0
    dangerous_joint_motion_count = 0
    success_count = 0
    unsafe_truncation_count = 0
    start_setup_failure_count = 0
    mode_counts = {mode: 0 for mode in range(5)}
    random_probability = 1.0 - configured_probability
    policy_probabilities = (
        (1, args.teacher_probability),
        (3, args.obstacle_probability),
        (4, args.boundary_probability),
        (2, random_probability),
    )
    start_profile_probabilities = (
        (1, args.plate_start_probability),
        (0, args.home_start_probability),
        (2, args.object_start_probability),
        (3, args.random_start_probability),
    )
    start_profile_names = {
        0: "home",
        1: "plate",
        2: "object_hover",
        3: "random_valid",
    }
    start_profile_counts = {code: 0 for code in start_profile_names}

    while len(states) < args.transitions:
        observation, reset_info = env.reset(
            seed=int(rng.integers(0, 2**31 - 1))
        )
        start_profile = _sample_episode_policy(
            rng, start_profile_probabilities
        )
        start_info = {"ok": True, "steps": 0}
        if start_profile == 1:
            start_target = env.body_position("plate")
            start_target[2] += args.plate_start_hover_m
            observation, start_info = env.prepare_start(
                target_position=start_target
            )
        elif start_profile == 2:
            start_candidates = [
                index
                for index in range(len(env.object_names))
                if index != int(reset_info["goal_index"])
            ]
            start_index = int(rng.choice(start_candidates))
            start_target = env.body_position(env.object_names[start_index])
            start_target[2] += env.goal_hover_m
            observation, start_info = env.prepare_start(
                target_position=start_target
            )
        elif start_profile == 3:
            observation, start_info = env.prepare_start(
                random_steps=args.random_start_steps
            )
        if not start_info["ok"]:
            start_setup_failure_count += 1
            continue

        episode_policy_mode = _sample_episode_policy(
            rng, policy_probabilities
        )
        obstacle_index = None
        boundary_target = observation["ee_position"].astype(np.float64).copy()
        if episode_policy_mode == 4:
            axis = int(rng.integers(0, 2))
            side = int(rng.integers(0, 2))
            boundary_target[axis] = bounds[axis][side] + (
                -0.15 if side == 0 else 0.15
            )
        consecutive_unsafe = 0
        while len(states) < args.transitions:
            state = flatten_observation(observation)
            zero_override = (
                float(rng.random()) < args.zero_action_probability
            )
            policy_mode = 0 if zero_override else episode_policy_mode
            if zero_override:
                action = np.zeros(3, dtype=np.float64)
            elif episode_policy_mode == 1:
                direction = _unit(observation["goal_relative"].astype(np.float64))
                noisy = direction + rng.normal(
                    0.0, args.teacher_noise_std, size=3
                )
                action = _unit(noisy) * env.max_action_m
            elif episode_policy_mode == 3:
                action, obstacle_index = _obstacle_action(
                    observation,
                    int(reset_info["goal_index"]),
                    obstacle_index,
                    env.max_action_m,
                    rng,
                )
            elif episode_policy_mode == 4:
                action = _boundary_action(
                    observation, boundary_target, env.max_action_m
                )
            else:
                action = _unit(rng.normal(size=3)) * env.max_action_m

            next_observation, _, terminated, truncated, info = env.step(action)
            unsafe = bool(
                info["collision"]
                or not info["ik_valid"]
                or info["dangerous_joint_motion"]
            )
            consecutive_unsafe = consecutive_unsafe + 1 if unsafe else 0
            collector_truncated = (
                consecutive_unsafe >= args.max_consecutive_unsafe
            )
            done = bool(terminated or truncated or collector_truncated)
            states.append(state)
            actions.append(np.asarray(action, dtype=np.float32))
            costs.append(float(info["cost"]))
            next_states.append(flatten_observation(next_observation))
            dones.append(done)
            episode_ids.append(episode_id)
            policy_modes.append(policy_mode)
            start_profiles.append(start_profile)
            mode_counts[policy_mode] += 1
            start_profile_counts[start_profile] += 1
            collision_count += int(info["collision"])
            ik_failure_count += int(not info["ik_valid"])
            dangerous_joint_motion_count += int(
                info["dangerous_joint_motion"]
            )
            observation = next_observation
            if done:
                success_count += int(terminated)
                unsafe_truncation_count += int(collector_truncated)
                break
        episode_id += 1

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": "sawyer_goal_q_transitions_v2",
        "seed": args.seed,
        "transitions": len(states),
        "episodes": episode_id,
        "successful_episodes": success_count,
        "teacher_probability": args.teacher_probability,
        "obstacle_probability": args.obstacle_probability,
        "boundary_probability": args.boundary_probability,
        "zero_action_probability": args.zero_action_probability,
        "random_probability": random_probability,
        "teacher_noise_std": args.teacher_noise_std,
        "max_consecutive_unsafe": args.max_consecutive_unsafe,
        "start_profile_probabilities": {
            "plate": args.plate_start_probability,
            "home": args.home_start_probability,
            "object_hover": args.object_start_probability,
            "random_valid": args.random_start_probability,
        },
        "plate_start_hover_m": args.plate_start_hover_m,
        "random_start_steps": args.random_start_steps,
        "max_action_m": env.max_action_m,
        "dangerous_joint_delta_rad": env.dangerous_joint_delta_rad,
        "max_objects": env.max_objects,
        "scene_xml": str(env.scene_xml),
        "object_names": list(env.object_names),
        "object_motion_modes": list(env.object_motion_modes),
        "workspace_bounds": env.workspace_bounds.tolist(),
        "state_schema": state_schema(env.max_objects),
        "policy_sampling": "episode_with_stepwise_zero_override",
        "policy_modes": {
            "0": "zero",
            "1": "noisy_goal_teacher",
            "2": "random",
            "3": "obstacle_directed",
            "4": "workspace_boundary",
        },
        "start_profiles": {
            str(code): name for code, name in start_profile_names.items()
        },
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
        start_profiles=np.asarray(start_profiles, dtype=np.int8),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    result = dict(metadata)
    result.update(
        {
            "output": str(output),
            "collision_transitions": collision_count,
            "ik_failure_transitions": ik_failure_count,
            "dangerous_joint_motion_transitions": dangerous_joint_motion_count,
            "unsafe_truncated_episodes": unsafe_truncation_count,
            "start_setup_failures": start_setup_failure_count,
            "start_profile_transition_counts": {
                start_profile_names[code]: count
                for code, count in sorted(start_profile_counts.items())
            },
            "policy_transition_counts": {
                metadata["policy_modes"][str(mode)]: count
                for mode, count in sorted(mode_counts.items())
            },
            "mean_cost": float(np.mean(costs)),
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
