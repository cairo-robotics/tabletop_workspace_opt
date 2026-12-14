#!/usr/bin/env python3
"""Offline closed-loop evaluator for POMDP-aware tabletop layouts.

The evaluator mirrors the online POMDP node's MaxEnt observation model,
Bayesian belief update, and one-step QMDP action selection. It evaluates every
candidate as the true goal over repeated noisy joystick rollouts.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimize_sandwich_layout import load_candidates, load_manual_labels


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_METADATA = os.path.join(PROJECT_ROOT, "config", "sandwich_candidate_metadata.example.yaml")
DEFAULT_LABELS = os.path.join(PROJECT_ROOT, "config", "sandwich_manual_labels.yaml")
DEFAULT_JSON = os.path.join(PROJECT_ROOT, "results", "pomdp_layout_evaluation.json")
DEFAULT_CSV = os.path.join(PROJECT_ROOT, "results", "pomdp_layout_evaluation.csv")
DEFAULT_PNG = os.path.join(PROJECT_ROOT, "results", "pomdp_layout_evaluation.png")


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def angle_deg(first, second):
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm < 1e-12 or second_norm < 1e-12:
        return 0.0
    cosine = float(np.dot(first, second)) / (first_norm * second_norm)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def goal_cost(state, goal, radius):
    return max(0.0, float(np.linalg.norm(np.asarray(state) - goal)) - float(radius))


def observation_actions(observed_action, count):
    magnitude = float(np.linalg.norm(observed_action))
    actions = [np.asarray(observed_action, dtype=np.float64)]
    for index in range(count):
        theta = 2.0 * math.pi * float(index) / float(count)
        action = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64) * magnitude
        if not any(float(np.linalg.norm(action - existing)) < 1e-6 for existing in actions):
            actions.append(action)
    return actions


def action_likelihood(state, observed_action, goal, radius, args):
    actions = observation_actions(observed_action, args.observation_action_directions)
    current = goal_cost(state, goal, radius)
    advantages = []
    for action in actions:
        next_cost = goal_cost(state + action, goal, radius)
        advantages.append(current - (float(np.linalg.norm(action)) + next_cost))
    utilities = np.asarray(advantages, dtype=np.float64)
    utilities *= float(args.rationality) / max(float(args.temperature), 1e-9)
    utilities -= float(np.max(utilities))
    probabilities = np.exp(utilities)
    probabilities /= max(float(np.sum(probabilities)), 1e-12)
    random_probability = 1.0 / float(len(actions))
    return (
        (1.0 - args.lapse_probability) * float(probabilities[0])
        + args.lapse_probability * random_probability
    )


def qmdp_action(state, human_action, belief, positions, radii, args):
    magnitude = float(np.linalg.norm(human_action))
    actions = [np.zeros(2, dtype=np.float64), np.asarray(human_action, dtype=np.float64)]
    for index in range(args.qmdp_action_directions):
        theta = 2.0 * math.pi * float(index) / float(args.qmdp_action_directions)
        actions.append(np.array([math.cos(theta), math.sin(theta)], dtype=np.float64) * magnitude)
    for goal in positions:
        actions.append(unit(goal - state) * magnitude)

    unique = []
    for action in actions:
        if not any(float(np.linalg.norm(action - existing)) < 1e-6 for existing in unique):
            unique.append(action)

    step = max(float(args.action_step_m), 1e-9)
    best_action = np.zeros(2, dtype=np.float64)
    best_cost = None
    human_cost = None
    for action in unique:
        expected = 0.0
        for probability, goal, radius in zip(belief, positions, radii):
            distance = goal_cost(state + action, goal, radius) / step
            effort = float(np.linalg.norm(action)) / step
            deviation = float(np.linalg.norm(action - human_action)) / step
            expected += float(probability) * (
                args.qmdp_distance_weight * distance
                + args.qmdp_effort_weight * effort
                + args.qmdp_user_deviation_weight * deviation
            )
        if float(np.linalg.norm(action - human_action)) < 1e-6:
            human_cost = float(expected)
        if best_cost is None or expected < best_cost:
            best_cost = float(expected)
            best_action = np.asarray(action, dtype=np.float64)
    return best_action, float(best_cost or 0.0), float(human_cost if human_cost is not None else best_cost or 0.0)


def noisy_user_action(state, goal, rng, args):
    direction = unit(goal - state)
    theta = math.atan2(float(direction[1]), float(direction[0]))
    theta += float(rng.normal(0.0, args.user_direction_noise_rad))
    return np.array([math.cos(theta), math.sin(theta)], dtype=np.float64) * args.action_step_m


def sample_start(rng, args):
    center = np.array([args.start_x, args.start_y], dtype=np.float64)
    if args.start_region_radius_m <= 0.0:
        return center
    radius = float(args.start_region_radius_m) * math.sqrt(float(rng.uniform()))
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    return center + radius * np.array([math.cos(theta), math.sin(theta)])


def simulate_rollout(true_index, positions, radii, rng, args):
    count = len(positions)
    initial_state = sample_start(rng, args)
    state = initial_state.copy()
    belief = np.ones(count, dtype=np.float64) / float(count)
    previous_top = None
    first_correct_step = None
    wrong_confident = 0
    confident_steps = 0
    switches = 0
    path_length = 0.0
    qmdp_better_steps = 0
    steering_angles = []
    crossed = set()
    min_non_target_clearance = float("inf")
    trajectory = [state.copy()]

    max_steps = max(1, int(math.ceil(args.max_duration_sec / args.evidence_interval_sec)))
    for step_index in range(max_steps):
        if goal_cost(state, positions[true_index], radii[true_index]) <= args.goal_tolerance_m:
            break

        # The online node holds both belief and assistance when the joystick is
        # idle. Model that wall-clock delay instead of assuming fresh evidence
        # at every update.
        if rng.uniform() < args.user_input_pause_probability:
            trajectory.append(state.copy())
            continue

        human_action = noisy_user_action(state, positions[true_index], rng, args)
        likelihoods = np.asarray(
            [
                action_likelihood(state, human_action, goal, radius, args)
                for goal, radius in zip(positions, radii)
            ],
            dtype=np.float64,
        )
        likelihoods = np.maximum(likelihoods, args.likelihood_floor)
        likelihoods /= max(float(np.sum(likelihoods)), 1e-12)
        uniform = np.ones(count, dtype=np.float64) / float(count)
        prior = args.belief_stickiness * belief + (1.0 - args.belief_stickiness) * uniform
        belief = prior * likelihoods
        belief /= max(float(np.sum(belief)), 1e-12)

        top_index = int(np.argmax(belief))
        sorted_belief = np.sort(belief)[::-1]
        margin = float(sorted_belief[0] - (sorted_belief[1] if count > 1 else 0.0))
        confident = bool(
            belief[top_index] >= args.confidence_threshold
            and margin >= args.confidence_margin_threshold
        )
        if previous_top is not None and top_index != previous_top:
            switches += 1
        previous_top = top_index
        if confident:
            confident_steps += 1
            if top_index == true_index and first_correct_step is None:
                first_correct_step = step_index + 1
            elif top_index != true_index:
                wrong_confident += 1

        selected_action, selected_cost, human_cost = qmdp_action(
            state, human_action, belief, positions, radii, args
        )
        if human_cost - selected_cost > 1e-9:
            qmdp_better_steps += 1
        steering_angles.append(angle_deg(selected_action, human_action))

        command = selected_action if args.execution_policy == "qmdp" else human_action
        physical_direction = unit(command)
        physical_scale = float(np.linalg.norm(command)) / max(args.action_step_m, 1e-9)
        physical_step = physical_direction * args.max_linear_mps * args.evidence_interval_sec * physical_scale
        state = state + physical_step
        path_length += float(np.linalg.norm(physical_step))
        trajectory.append(state.copy())

        for other_index, (goal, radius) in enumerate(zip(positions, radii)):
            if other_index == true_index:
                continue
            clearance = float(np.linalg.norm(state - goal)) - float(radius)
            min_non_target_clearance = min(min_non_target_clearance, clearance)
            if clearance <= args.crossing_clearance_m:
                crossed.add(other_index)

    steps = len(trajectory) - 1
    direct = goal_cost(initial_state, positions[true_index], radii[true_index])
    reached = goal_cost(state, positions[true_index], radii[true_index]) <= args.goal_tolerance_m
    first_correct_steps = first_correct_step if first_correct_step is not None else max_steps
    return {
        "reached": bool(reached),
        "steps": int(steps),
        "duration_sec": float(steps * args.evidence_interval_sec),
        "first_correct_steps": int(first_correct_steps),
        "first_correct_sec": float(first_correct_steps * args.evidence_interval_sec),
        "first_correct_observed": bool(first_correct_step is not None),
        "wrong_confident_count": int(wrong_confident),
        "confident_steps": int(confident_steps),
        "false_confident_rate": float(wrong_confident) / float(confident_steps) if confident_steps else 0.0,
        "intent_switch_count": int(switches),
        "path_length_m": float(path_length),
        "path_excess_ratio": max(0.0, float(path_length) / max(direct, 1e-9) - 1.0),
        "non_target_crossing_count": int(len(crossed)),
        "min_non_target_clearance_m": float(min_non_target_clearance),
        "mean_steering_angle_deg": float(np.mean(steering_angles)) if steering_angles else 0.0,
        "max_steering_angle_deg": float(np.max(steering_angles)) if steering_angles else 0.0,
        "qmdp_better_action_rate": float(qmdp_better_steps) / float(max(steps, 1)),
        "final_true_goal_probability": float(belief[true_index]),
        "final_top_index": int(np.argmax(belief)),
        "trajectory_xy": [[float(x), float(y)] for x, y in trajectory],
        "start_xy": [float(initial_state[0]), float(initial_state[1])],
    }


def aggregate_goal(candidate, rollouts):
    numeric_keys = [
        "duration_sec", "first_correct_steps", "first_correct_sec",
        "wrong_confident_count", "false_confident_rate", "intent_switch_count",
        "path_length_m", "path_excess_ratio", "non_target_crossing_count",
        "min_non_target_clearance_m", "mean_steering_angle_deg",
        "max_steering_angle_deg", "qmdp_better_action_rate",
        "final_true_goal_probability",
    ]
    row = {
        "candidate_id": candidate.candidate_id,
        "object_name": candidate.object_name,
        "rollouts": len(rollouts),
        "reach_rate": float(np.mean([item["reached"] for item in rollouts])),
        "first_correct_rate": float(np.mean([item["first_correct_observed"] for item in rollouts])),
        "final_match_rate": 0.0,
    }
    for key in numeric_keys:
        values = np.asarray([float(item[key]) for item in rollouts], dtype=np.float64)
        row["mean_" + key] = float(np.mean(values))
        row["p90_" + key] = float(np.percentile(values, 90))
        row["worst_" + key] = float(np.max(values))
    return row


def load_layout(args):
    candidate_ids = [item.strip() for item in args.candidate_ids.split(",") if item.strip()]
    manual_labels = load_manual_labels(args.manual_label_yaml)
    if not args.layout_json:
        missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in manual_labels]
        if missing:
            raise RuntimeError(
                "Manual-label YAML is incomplete (missing {}). Evaluate before picked labels are "
                "removed, or pass a complete --layout-json.".format(",".join(missing))
            )
    candidates = load_candidates(args.candidate_metadata_yaml, args.manual_label_yaml, candidate_ids)
    positions = np.vstack([candidate.initial_xy for candidate in candidates]).astype(np.float64)
    radii = np.asarray([candidate.radius_m for candidate in candidates], dtype=np.float64)
    if args.layout_json:
        with open(args.layout_json, encoding="utf-8") as handle:
            payload = json.load(handle)
        layout = payload.get(args.layout_key)
        if not isinstance(layout, dict):
            raise RuntimeError("{} has no object {}".format(args.layout_json, args.layout_key))
        for index, candidate in enumerate(candidates):
            item = layout.get(candidate.candidate_id, {})
            xy = item.get("xy") if isinstance(item, dict) else None
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                raise RuntimeError("Layout is missing candidate {}".format(candidate.candidate_id))
            positions[index] = [float(xy[0]), float(xy[1])]
        payload_ids = [str(value) for value in payload.get("candidate_ids", [])]
        payload_radii = payload.get("radii_m", [])
        if len(payload_ids) == len(payload_radii):
            radius_by_id = {
                candidate_id: float(radius)
                for candidate_id, radius in zip(payload_ids, payload_radii)
            }
            radii = np.asarray(
                [radius_by_id.get(candidate.candidate_id, radii[index]) for index, candidate in enumerate(candidates)],
                dtype=np.float64,
            )
    return candidates, positions, radii


def plot_results(rows, output_path):
    labels = [row["object_name"].replace("_", " ").title() for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("POMDP-Aware Layout Evaluation", fontsize=18, fontweight="bold")

    axes[0, 0].bar(x, [row["mean_first_correct_sec"] for row in rows], color="#2A9D8F")
    axes[0, 0].set_title("First Correct Confident Prediction")
    axes[0, 0].set_ylabel("Mean active-input time (s)")

    axes[0, 1].bar(x, [row["mean_false_confident_rate"] for row in rows], color="#D1495B")
    axes[0, 1].set_title("False-Confident Rate")
    axes[0, 1].set_ylabel("Mean rate")
    axes[0, 1].set_ylim(bottom=0.0)

    axes[1, 0].bar(x, [row["mean_non_target_crossing_count"] for row in rows], color="#F28E2B")
    axes[1, 0].set_title("Non-Target Goal Regions Crossed")
    axes[1, 0].set_ylabel("Mean unique regions")

    axes[1, 1].bar(x, [row["mean_path_excess_ratio"] for row in rows], color="#7A5195")
    axes[1, 1].set_title("Path Excess Over Direct Route")
    axes[1, 1].set_ylabel("Mean excess ratio")

    for axis in axes.flat:
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-metadata-yaml", default=DEFAULT_METADATA)
    parser.add_argument("--manual-label-yaml", default=DEFAULT_LABELS)
    parser.add_argument("--candidate-ids", default="30,31,32,33,34,35,36")
    parser.add_argument("--layout-json", default="")
    parser.add_argument("--layout-key", default="optimized_positions", choices=["initial_positions", "optimized_positions"])
    parser.add_argument("--start-x", type=float, default=0.40)
    parser.add_argument("--start-y", type=float, default=-0.30)
    parser.add_argument("--start-region-radius-m", type=float, default=0.0)
    parser.add_argument("--uniform-object-radius-m", type=float, default=0.0)
    parser.add_argument("--rollouts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execution-policy", choices=["qmdp", "human"], default="qmdp")
    parser.add_argument("--max-duration-sec", type=float, default=60.0)
    parser.add_argument("--evidence-interval-sec", type=float, default=0.20)
    parser.add_argument("--max-linear-mps", type=float, default=0.010)
    parser.add_argument("--action-step-m", type=float, default=0.025)
    parser.add_argument("--goal-tolerance-m", type=float, default=0.005)
    parser.add_argument("--crossing-clearance-m", type=float, default=0.015)
    parser.add_argument("--user-direction-noise-rad", type=float, default=0.15)
    parser.add_argument(
        "--user-input-pause-probability", type=float, default=0.0,
        help="Probability that an evidence interval contains no user input or belief update.")
    parser.add_argument(
        "--layout-position-sigma-m", type=float, default=0.0,
        help="Independent per-object placement error sampled once per rollout.")
    parser.add_argument(
        "--layout-position-max-m", type=float, default=0.0,
        help="Maximum radial placement error per object; <=0 disables clipping.")
    parser.add_argument("--rationality", type=float, default=28.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lapse-probability", type=float, default=0.05)
    parser.add_argument("--likelihood-floor", type=float, default=0.0001)
    parser.add_argument("--belief-stickiness", type=float, default=1.0)
    parser.add_argument("--observation-action-directions", type=int, default=16)
    parser.add_argument("--confidence-threshold", type=float, default=0.48)
    parser.add_argument("--confidence-margin-threshold", type=float, default=0.20)
    parser.add_argument("--qmdp-action-directions", type=int, default=8)
    parser.add_argument("--qmdp-distance-weight", type=float, default=1.0)
    parser.add_argument("--qmdp-effort-weight", type=float, default=0.05)
    parser.add_argument("--qmdp-user-deviation-weight", type=float, default=0.25)
    parser.add_argument("--weight-first-correct", type=float, default=1.0)
    parser.add_argument("--weight-false-confident", type=float, default=5.0)
    parser.add_argument("--weight-switches", type=float, default=0.5)
    parser.add_argument("--weight-crossings", type=float, default=2.0)
    parser.add_argument("--weight-path-excess", type=float, default=2.0)
    parser.add_argument("--output-json", default=DEFAULT_JSON)
    parser.add_argument("--output-csv", default=DEFAULT_CSV)
    parser.add_argument("--output-png", default=DEFAULT_PNG)
    return parser.parse_args()


def main():
    args = parse_args()
    candidates, positions, radii = load_layout(args)
    if args.uniform_object_radius_m > 0.0:
        radii = np.full(len(candidates), float(args.uniform_object_radius_m), dtype=np.float64)
    rng = np.random.default_rng(args.seed)
    per_goal_rollouts = defaultdict(list)
    for true_index, candidate in enumerate(candidates):
        for _ in range(args.rollouts):
            rollout_positions = positions.copy()
            if args.layout_position_sigma_m > 0.0:
                perturbation = rng.normal(
                    0.0,
                    args.layout_position_sigma_m,
                    size=rollout_positions.shape,
                )
                if args.layout_position_max_m > 0.0:
                    norms = np.linalg.norm(perturbation, axis=1, keepdims=True)
                    scales = np.minimum(
                        1.0,
                        args.layout_position_max_m / np.maximum(norms, 1e-12),
                    )
                    perturbation *= scales
                rollout_positions += perturbation
            result = simulate_rollout(
                true_index, rollout_positions, radii, rng, args)
            result["final_matches_true_goal"] = result["final_top_index"] == true_index
            per_goal_rollouts[candidate.candidate_id].append(result)

    rows = []
    for candidate in candidates:
        row = aggregate_goal(candidate, per_goal_rollouts[candidate.candidate_id])
        row["final_match_rate"] = float(np.mean([
            item["final_matches_true_goal"]
            for item in per_goal_rollouts[candidate.candidate_id]
        ]))
        rows.append(row)

    mean_first = float(np.mean([row["mean_first_correct_sec"] for row in rows]))
    worst_first = float(np.max([row["p90_first_correct_sec"] for row in rows]))
    mean_false = float(np.mean([row["mean_false_confident_rate"] for row in rows]))
    mean_switches = float(np.mean([row["mean_intent_switch_count"] for row in rows]))
    mean_crossings = float(np.mean([row["mean_non_target_crossing_count"] for row in rows]))
    mean_path_excess = float(np.mean([row["mean_path_excess_ratio"] for row in rows]))
    loss = (
        args.weight_first_correct * worst_first
        + args.weight_false_confident * mean_false
        + args.weight_switches * mean_switches
        + args.weight_crossings * mean_crossings
        + args.weight_path_excess * mean_path_excess
    )
    summary = {
        "layout_source": args.layout_json or args.manual_label_yaml,
        "layout_key": args.layout_key if args.layout_json else "manual_labels",
        "execution_policy": args.execution_policy,
        "rollouts_per_goal": int(args.rollouts),
        "seed": int(args.seed),
        "mean_first_correct_sec": mean_first,
        "worst_p90_first_correct_sec": worst_first,
        "mean_false_confident_rate": mean_false,
        "mean_intent_switch_count": mean_switches,
        "mean_non_target_crossing_count": mean_crossings,
        "mean_path_excess_ratio": mean_path_excess,
        "mean_reach_rate": float(np.mean([row["reach_rate"] for row in rows])),
        "mean_final_match_rate": float(np.mean([row["final_match_rate"] for row in rows])),
        "composite_loss": float(loss),
        "fitness": float(-loss),
    }
    payload = {
        "summary": summary,
        "parameters": vars(args),
        "positions": {
            candidate.candidate_id: {
                "object_name": candidate.object_name,
                "xy": [float(value) for value in positions[index]],
                "radius_m": float(radii[index]),
            }
            for index, candidate in enumerate(candidates)
        },
        "per_goal": rows,
    }

    for path in (args.output_json, args.output_csv, args.output_png):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, args.output_png)
    print(json.dumps({
        **summary,
        "output_json": args.output_json,
        "output_csv": args.output_csv,
        "output_png": args.output_png,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
