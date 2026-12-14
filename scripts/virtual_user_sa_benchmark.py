#!/usr/bin/env python3
"""Minimal reproducible virtual-user shared-autonomy benchmark.

This deliberately has no ROS or MuJoCo dependency.  It establishes the
experiment contract before either component is introduced.
"""

import argparse
import csv
import json
import math
import os
from dataclasses import asdict, dataclass

import numpy as np


POLICIES = ("manual", "bayesian", "pomdp")


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def angle_deg(first, second):
    a, b = unit(first), unit(second)
    if not np.any(a) or not np.any(b):
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


@dataclass
class Config:
    dt: float = 0.1
    speed_mps: float = 0.12
    max_steps: int = 160
    goal_tolerance_m: float = 0.035
    direction_noise_rad: float = 0.22
    lapse_probability: float = 0.03
    rationality: float = 8.0
    belief_floor: float = 1e-6
    belief_stickiness: float = 0.98
    assist_gain: float = 0.70
    commit_threshold: float = 0.70
    qmdp_deviation_weight: float = 0.05


DEFAULT_LAYOUT = {
    "start": [0.0, 0.0],
    "goals": {
        "left": [0.55, 0.22],
        "center": [0.62, 0.0],
        "right": [0.55, -0.22],
    },
}


def make_disturbances(seed, config):
    """Exogenous user disturbances shared by all policies in a paired trial."""
    rng = np.random.default_rng(seed)
    return {
        "angle_noise": rng.normal(0.0, config.direction_noise_rad, config.max_steps),
        "lapse": rng.random(config.max_steps) < config.lapse_probability,
        "lapse_angle": rng.uniform(-math.pi, math.pi, config.max_steps),
    }


def virtual_user(state, true_goal, step, disturbances, config):
    desired = unit(true_goal - state)
    base_angle = math.atan2(float(desired[1]), float(desired[0]))
    if disturbances["lapse"][step]:
        theta = float(disturbances["lapse_angle"][step])
    else:
        theta = base_angle + float(disturbances["angle_noise"][step])
    return np.array([math.cos(theta), math.sin(theta)]) * config.speed_mps


def update_belief(state, user_velocity, goals, belief, config):
    user_direction = unit(user_velocity)
    likelihood = np.array([
        math.exp(config.rationality * float(np.dot(user_direction, unit(goal - state))))
        for goal in goals
    ])
    likelihood = np.maximum(likelihood, config.belief_floor)
    uniform = np.ones(len(goals)) / len(goals)
    prior = config.belief_stickiness * belief + (1.0 - config.belief_stickiness) * uniform
    posterior = prior * likelihood
    return posterior / posterior.sum()


def bayesian_action(state, user_velocity, goals, belief, config):
    top = int(np.argmax(belief))
    # Assistance grows continuously with confidence and never fully overrides.
    alpha = config.assist_gain * float(belief[top])
    assist = unit(goals[top] - state) * config.speed_mps
    return unit((1.0 - alpha) * user_velocity + alpha * assist) * config.speed_mps


def pomdp_action(state, user_velocity, goals, belief, config):
    """One-step QMDP action over human, goal-directed, and compass actions."""
    candidates = [unit(user_velocity)]
    candidates.extend(unit(goal - state) for goal in goals)
    for theta in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
        candidates.append(np.array([math.cos(theta), math.sin(theta)]))
    best, best_cost = candidates[0], float("inf")
    next_distance_scale = config.speed_mps * config.dt
    for direction in candidates:
        next_state = state + direction * next_distance_scale
        expected_distance = sum(
            float(probability) * float(np.linalg.norm(goal - next_state))
            for probability, goal in zip(belief, goals)
        ) / max(next_distance_scale, 1e-12)
        deviation = float(np.linalg.norm(unit(direction) - unit(user_velocity)))
        cost = expected_distance + config.qmdp_deviation_weight * deviation
        if cost < best_cost:
            best, best_cost = direction, cost
    return unit(best) * config.speed_mps


def run_episode(policy, true_index, goal_ids, goals, start, disturbances, config):
    state = start.copy()
    belief = np.ones(len(goals)) / len(goals)
    path_length = 0.0
    conflicts = []
    wrong_commit_steps = 0
    records = []
    reached = False

    for step in range(config.max_steps):
        if np.linalg.norm(goals[true_index] - state) <= config.goal_tolerance_m:
            reached = True
            break
        user = virtual_user(state, goals[true_index], step, disturbances, config)
        belief = update_belief(state, user, goals, belief, config)
        if policy == "manual":
            executed = user
        elif policy == "bayesian":
            executed = bayesian_action(state, user, goals, belief, config)
        else:
            executed = pomdp_action(state, user, goals, belief, config)

        top = int(np.argmax(belief))
        committed = float(belief[top]) >= config.commit_threshold
        wrong_commit_steps += int(committed and top != true_index)
        conflict = angle_deg(user, executed)
        next_state = state + executed * config.dt
        path_length += float(np.linalg.norm(next_state - state))
        records.append({
            "step": step,
            "time_sec": step * config.dt,
            "state_xy": state.tolist(),
            "true_goal": goal_ids[true_index],
            "user_command_xy": user.tolist(),
            "executed_command_xy": executed.tolist(),
            "belief": {key: float(value) for key, value in zip(goal_ids, belief)},
            "top_goal": goal_ids[top],
            "committed": committed,
            "control_conflict_deg": conflict,
        })
        conflicts.append(conflict)
        state = next_state

    if np.linalg.norm(goals[true_index] - state) <= config.goal_tolerance_m:
        reached = True
    # The task ends at the tolerance boundary, not at the goal center.
    required_distance = max(
        0.0,
        float(np.linalg.norm(goals[true_index] - start)) - config.goal_tolerance_m,
    )
    return {
        "success": reached,
        "steps": len(records),
        "completion_time_sec": len(records) * config.dt,
        "path_length_m": path_length,
        "path_efficiency": min(1.0, required_distance / path_length) if path_length else 0.0,
        "mean_control_conflict_deg": float(np.mean(conflicts)) if conflicts else 0.0,
        "wrong_commit_steps": wrong_commit_steps,
        "final_true_goal_probability": float(belief[true_index]),
        "records": records,
    }


def run_benchmark(layout, episodes_per_goal, seed, config, log_path=None):
    goal_ids = list(layout["goals"])
    goals = np.asarray([layout["goals"][key] for key in goal_ids], dtype=float)
    start = np.asarray(layout["start"], dtype=float)
    results = []
    log_handle = open(log_path, "w", encoding="utf-8") if log_path else None
    try:
        for true_index, goal_id in enumerate(goal_ids):
            for trial in range(episodes_per_goal):
                episode_seed = int(seed + true_index * 100000 + trial)
                disturbances = make_disturbances(episode_seed, config)
                for policy in POLICIES:
                    outcome = run_episode(
                        policy, true_index, goal_ids, goals, start,
                        disturbances, config,
                    )
                    episode_id = "{}-{:04d}".format(goal_id, trial)
                    row = {key: value for key, value in outcome.items() if key != "records"}
                    row.update({"episode_id": episode_id, "episode_seed": episode_seed,
                                "true_goal": goal_id, "policy": policy})
                    results.append(row)
                    if log_handle:
                        for record in outcome["records"]:
                            log_handle.write(json.dumps({
                                "episode_id": episode_id, "episode_seed": episode_seed,
                                "policy": policy, **record,
                            }, sort_keys=True) + "\n")
    finally:
        if log_handle:
            log_handle.close()
    return results


def summarize(results):
    summary = {}
    for policy in POLICIES:
        rows = [row for row in results if row["policy"] == policy]
        summary[policy] = {
            "episodes": len(rows),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "mean_completion_time_sec": float(np.mean([row["completion_time_sec"] for row in rows])),
            "mean_path_efficiency": float(np.mean([row["path_efficiency"] for row in rows])),
            "mean_control_conflict_deg": float(np.mean([row["mean_control_conflict_deg"] for row in rows])),
            "mean_wrong_commit_steps": float(np.mean([row["wrong_commit_steps"] for row in rows])),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-per-goal", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--output-dir", default="results/virtual_user_sa_minimal")
    parser.add_argument("--layout-json", default="")
    args = parser.parse_args()
    layout = DEFAULT_LAYOUT
    if args.layout_json:
        with open(args.layout_json, encoding="utf-8") as handle:
            layout = json.load(handle)
    os.makedirs(args.output_dir, exist_ok=True)
    config = Config()
    log_path = os.path.join(args.output_dir, "steps.jsonl")
    results = run_benchmark(layout, args.episodes_per_goal, args.seed, config, log_path)
    summary = summarize(results)
    payload = {"contract_version": 1, "layout": layout, "config": asdict(config),
               "seed": args.seed, "summary": summary}
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    with open(os.path.join(args.output_dir, "episodes.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Outputs: {}".format(os.path.abspath(args.output_dir)))


if __name__ == "__main__":
    main()
