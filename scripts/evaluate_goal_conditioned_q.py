#!/usr/bin/env python3
"""Evaluate a learned goal-conditioned Q policy in closed-loop MuJoCo rollouts."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def _package_root():
    return Path(__file__).resolve().parents[1]


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm <= 1e-12 else vector / norm


def _mean(rows, key):
    values = [float(row[key]) for row in rows]
    return float(np.mean(values)) if values else 0.0


def _aggregate(rows):
    successful = [row for row in rows if row["success"]]
    inference = [
        value
        for row in rows
        for value in row["inference_latency_ms"]
    ]
    return {
        "episodes": len(rows),
        "success_rate": _mean(rows, "success"),
        "collision_episode_rate": _mean(rows, "collision"),
        "ik_failure_episode_rate": _mean(rows, "ik_failure"),
        "dangerous_joint_motion_episode_rate": _mean(
            rows, "dangerous_joint_motion"
        ),
        "start_setup_failure_rate": _mean(rows, "start_setup_failure"),
        "timeout_rate": _mean(rows, "timeout"),
        "mean_steps": _mean(rows, "steps"),
        "mean_steps_success": _mean(successful, "steps"),
        "mean_path_length_m": _mean(rows, "path_length_m"),
        "mean_accumulated_cost": _mean(rows, "accumulated_cost"),
        "mean_final_goal_distance_m": _mean(rows, "final_goal_distance_m"),
        "mean_inference_latency_ms": float(np.mean(inference)) if inference else 0.0,
        "p95_inference_latency_ms": (
            float(np.quantile(inference, 0.95)) if inference else 0.0
        ),
    }


class LearnedPolicy:
    def __init__(self, checkpoint_path, device):
        package_root = _package_root()
        sys.path.insert(0, str(package_root / "src"))
        from learned_q.model import GoalConditionedQNetwork, candidate_actions

        self._candidate_actions = candidate_actions
        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = torch.load(str(self.checkpoint_path), map_location=self.device)
        self.model = GoalConditionedQNetwork(
            int(checkpoint["state_dim"]),
            int(checkpoint.get("action_dim", 3)),
            tuple(checkpoint.get("hidden_dims", (256, 256, 128))),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.state_mean = np.asarray(checkpoint["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(checkpoint["state_std"], dtype=np.float32)
        self.max_action_m = float(checkpoint["max_action_m"])
        self.schema = checkpoint["state_schema"]

    def action(self, observation):
        from learned_q.model import flatten_observation

        raw_state = flatten_observation(observation)
        candidates = self._candidate_actions(
            raw_state[None, :],
            self.schema,
            self.max_action_m,
        )[0]
        normalized_state = (raw_state - self.state_mean) / self.state_std
        with torch.no_grad():
            state = torch.as_tensor(
                normalized_state,
                dtype=torch.float32,
                device=self.device,
            )[None, :].expand(len(candidates), -1)
            actions = torch.as_tensor(
                candidates / self.max_action_m,
                dtype=torch.float32,
                device=self.device,
            )
            values = self.model(state, actions)
            selected = int(torch.argmin(values).item())
        return candidates[selected].astype(np.float64)


def _make_environment(args):
    package_root = _package_root()
    sys.path.insert(0, str(package_root / "src"))
    sys.path.insert(0, str(package_root / "scripts"))
    from generate_mujoco_scene import generate, load_scene_config
    from learned_q import SawyerGoalQEnv

    specification = load_scene_config(args.scene_config)
    scene_xml, _ = generate(args.scene_config)
    return SawyerGoalQEnv(
        scene_xml=scene_xml,
        object_names=specification["object_names"],
        max_episode_steps=args.max_episode_steps,
        workspace_bounds=specification["workspace_bounds"],
        min_object_separation_m=specification["min_object_separation_m"],
        seed=args.seed,
    )


def _prepare_start(
    env,
    observation,
    reset_info,
    start_profile,
    object_start_index,
    args,
):
    if start_profile == "plate":
        target = env.body_position("plate")
        target[2] += args.plate_start_hover_m
        return env.prepare_start(target_position=target)
    if start_profile == "object_hover":
        candidates = [
            index
            for index in range(len(env.object_names))
            if index != int(reset_info["goal_index"])
        ]
        selected = candidates[int(object_start_index) % len(candidates)]
        target = env.body_position(env.object_names[selected])
        target[2] += env.goal_hover_m
        return env.prepare_start(target_position=target)
    if start_profile == "random_valid":
        return env.prepare_start(random_steps=args.random_start_steps)
    return observation, {"ok": True, "steps": 0}


def _run_episode(
    env,
    policy_name,
    learned_policy,
    seed,
    goal_index,
    start_profile,
    object_start_index,
    args,
):
    observation, reset_info = env.reset(
        seed=seed,
        options={"goal_index": goal_index},
    )
    observation, start_info = _prepare_start(
        env,
        observation,
        reset_info,
        start_profile,
        object_start_index,
        args,
    )
    path_length = 0.0
    accumulated_cost = 0.0
    collision = False
    ik_failure = False
    dangerous_joint_motion = False
    inference_latency_ms = []
    terminated = False
    truncated = False
    info = {
        "goal_distance_m": float(reset_info["goal_distance_m"]),
    }

    for step in range(1, env.max_episode_steps + 1):
        started = time.perf_counter()
        if policy_name == "learned":
            action = learned_policy.action(observation)
        elif policy_name == "direct_goal":
            action = _unit(
                observation["goal_relative"].astype(np.float64)
            ) * env.max_action_m
        else:
            raise ValueError("unknown policy '{}'".format(policy_name))
        inference_latency_ms.append((time.perf_counter() - started) * 1000.0)

        observation, _, terminated, truncated, info = env.step(action)
        path_length += float(np.linalg.norm(info["executed_ee_delta_xyz"]))
        accumulated_cost += float(info["cost"])
        collision = collision or bool(info["collision"])
        ik_failure = ik_failure or not bool(info["ik_valid"])
        dangerous_joint_motion = (
            dangerous_joint_motion
            or bool(info["dangerous_joint_motion"])
        )
        if (
            collision
            or ik_failure
            or dangerous_joint_motion
            or terminated
            or truncated
        ):
            break

    success = bool(
        start_info["ok"]
        and terminated
        and not collision
        and not ik_failure
        and not dangerous_joint_motion
    )
    return {
        "policy": policy_name,
        "seed": int(seed),
        "goal_index": int(goal_index),
        "goal_name": str(reset_info["goal_name"]),
        "start_profile": start_profile,
        "start_setup_failure": not bool(start_info["ok"]),
        "success": success,
        "collision": collision,
        "ik_failure": ik_failure,
        "dangerous_joint_motion": dangerous_joint_motion,
        "timeout": bool(
            not success
            and start_info["ok"]
            and not collision
            and not ik_failure
            and not dangerous_joint_motion
        ),
        "steps": int(step),
        "path_length_m": path_length,
        "accumulated_cost": accumulated_cost,
        "final_goal_distance_m": float(info["goal_distance_m"]),
        "inference_latency_ms": inference_latency_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="results/learned_q/sandwich_goal_q_model.pt",
    )
    parser.add_argument(
        "--scene-config",
        default="config/scenes/scene_sandwich_training.yaml",
    )
    parser.add_argument("--episodes", type=int, default=140)
    parser.add_argument("--max-episode-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=3031)
    parser.add_argument("--plate-start-probability", type=float, default=0.50)
    parser.add_argument("--home-start-probability", type=float, default=0.20)
    parser.add_argument("--object-start-probability", type=float, default=0.20)
    parser.add_argument("--random-start-probability", type=float, default=0.10)
    parser.add_argument("--plate-start-hover-m", type=float, default=0.12)
    parser.add_argument("--random-start-steps", type=int, default=8)
    parser.add_argument(
        "--policies",
        default="learned,direct_goal",
        help="Comma-separated subset of learned,direct_goal",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        default="results/learned_q/sandwich_goal_q_closed_loop.json",
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_episode_steps <= 0:
        parser.error("--episodes and --max-episode-steps must be positive")
    start_probabilities = np.asarray(
        [
            args.home_start_probability,
            args.plate_start_probability,
            args.object_start_probability,
            args.random_start_probability,
        ],
        dtype=np.float64,
    )
    if np.any(start_probabilities < 0.0) or not np.isclose(
        float(start_probabilities.sum()), 1.0
    ):
        parser.error("start profile probabilities must be non-negative and sum to 1")
    start_profile_names = (
        "home",
        "plate",
        "object_hover",
        "random_valid",
    )

    policies = tuple(
        value.strip() for value in args.policies.split(",") if value.strip()
    )
    allowed = {"learned", "direct_goal"}
    if not policies or any(policy not in allowed for policy in policies):
        parser.error("--policies must contain learned and/or direct_goal")

    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    learned_policy = (
        LearnedPolicy(args.checkpoint, device) if "learned" in policies else None
    )
    env = _make_environment(args)
    rng = np.random.default_rng(args.seed)
    episode_seeds = rng.integers(0, 2**31 - 1, size=args.episodes)
    start_profile_indices = rng.choice(
        len(start_profile_names),
        size=args.episodes,
        p=start_probabilities,
    )
    object_start_indices = rng.integers(
        0, max(len(env.object_names) - 1, 1), size=args.episodes
    )
    rows = []
    try:
        for episode, episode_seed in enumerate(episode_seeds):
            goal_index = episode % len(env.object_names)
            start_profile = start_profile_names[
                int(start_profile_indices[episode])
            ]
            for policy_name in policies:
                rows.append(
                    _run_episode(
                        env,
                        policy_name,
                        learned_policy,
                        int(episode_seed),
                        goal_index,
                        start_profile,
                        int(object_start_indices[episode]),
                        args,
                    )
                )
    finally:
        env.close()

    summary = {}
    per_goal = {}
    per_start_profile = {}
    for policy_name in policies:
        policy_rows = [row for row in rows if row["policy"] == policy_name]
        summary[policy_name] = _aggregate(policy_rows)
        grouped = defaultdict(list)
        for row in policy_rows:
            grouped[row["goal_name"]].append(row)
        per_goal[policy_name] = {
            goal_name: _aggregate(goal_rows)
            for goal_name, goal_rows in sorted(grouped.items())
        }
        grouped_starts = defaultdict(list)
        for row in policy_rows:
            grouped_starts[row["start_profile"]].append(row)
        per_start_profile[policy_name] = {
            start_profile: _aggregate(start_rows)
            for start_profile, start_rows in sorted(grouped_starts.items())
        }

    result = {
        "version": "goal_conditioned_q_closed_loop_v1",
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "scene_config": str(Path(args.scene_config).expanduser().resolve()),
        "seed": args.seed,
        "paired_layouts": args.episodes,
        "max_episode_steps": args.max_episode_steps,
        "device": device,
        "start_profile_probabilities": {
            name: float(probability)
            for name, probability in zip(
                start_profile_names, start_probabilities
            )
        },
        "summary": summary,
        "per_goal": per_goal,
        "per_start_profile": per_start_profile,
        "episodes": rows,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({**result, "episodes": "written to output"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
