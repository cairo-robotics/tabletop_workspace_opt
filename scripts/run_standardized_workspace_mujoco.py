#!/usr/bin/env python3
"""Standardized workspace experiment for multiple intent/assistance methods."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_headless_sa_layouts import make_config
from learned_q import SawyerGoalQEnv
from learned_q.online_backend import LearnedQBackend, LearnedQBackendError
from run_llm_sa_closed_loop_pilot import LLMJoystickUser
from run_vlm_pomdp_learned_q_mujoco import (
    IDS, candidate_actions, goal_conditioned_states, load_xy, unit, update_belief,
)
from shared_autonomy.headless_virtual_user_sim import clamp_planar_angle
from vlm_visual_user import VLMJoystickUser, render_operator_view


def prediction(belief):
    order = np.sort(belief)[::-1]
    top = int(np.argmax(belief))
    return top, float(order[0]), float(order[0] - order[1])


def nearest_direction_belief(ee_xy, goal_xy, human_xy, rationality):
    """Memoryless held-out decoder based only on the current joystick direction.

    Unlike the Bayesian decoder, this method has no prior, temporal filtering,
    or belief stickiness.  Softmax normalization makes its confidence compatible
    with the experiment's existing commit gate without sharing belief dynamics.
    """
    if float(np.linalg.norm(human_xy)) <= 1e-12:
        return np.ones(len(goal_xy), dtype=np.float64) / len(goal_xy)
    direction = unit(human_xy)
    scores = np.asarray([
        rationality * float(np.dot(direction, unit(goal - ee_xy)))
        for goal in goal_xy
    ], dtype=np.float64)
    scores -= float(np.max(scores))
    likelihood = np.exp(scores)
    return likelihood / max(float(likelihood.sum()), 1e-12)


def save_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(str(temporary), str(path))


def qmdp_action(observation, env, backend, belief, human, args):
    ee = np.asarray(observation["ee_position"], dtype=np.float64)
    raw_states, object_positions = goal_conditioned_states(observation, env)
    goals = object_positions + np.asarray([0.0, 0.0, env.goal_hover_m])
    actions = candidate_actions(
        human, goals, ee, env.max_action_m, args.action_directions)
    q_costs, diagnostics = backend.evaluate(raw_states, actions)
    expected = belief @ q_costs
    expected += args.deviation_weight * np.linalg.norm(
        actions - human[None, :], axis=1) / env.max_action_m
    selected = actions[int(np.argmin(expected))].astype(np.float64)
    assisted = ((1.0 - args.assistance_blend) * human
                + args.assistance_blend * selected)
    guarded, triggered, angle = clamp_planar_angle(
        human[:2], assisted[:2], args.guard_angle_deg)
    assisted[:2] = guarded
    return assisted, {
        "selected_action_xyz": selected.tolist(),
        "expected_q_cost": float(np.min(expected)),
        "guard_triggered": bool(triggered),
        "pre_guard_angle_deg": float(angle),
        **diagnostics,
    }


def bayesian_action(ee, goals, belief, human, config, max_step):
    top, confidence, _ = prediction(belief)
    human_fraction = min(1.0, float(np.linalg.norm(human)) / max(max_step, 1e-12))
    assist = unit(goals[top] - ee) * max_step * human_fraction
    alpha = float(np.clip(config.assist_gain * confidence, 0.0, 1.0))
    action = (1.0 - alpha) * human + alpha * assist
    return action, {"top_goal": top, "alpha": alpha}


def run_episode(env, backend, layout_xy, condition, algorithm, target_index,
                repetition, seed, args, names):
    observation, _ = env.reset(
        seed=seed, options={"goal_index": target_index, "object_xy": layout_xy})
    plate = env.body_position("plate")
    plate[2] += args.plate_start_hover_m
    observation, start_info = env.prepare_start(target_position=plate)
    config = make_config(args.noise_profile)
    dt = float(env.model.opt.timestep) * env.frame_skip
    config.dt = dt
    if args.provider == "openai_vision":
        user = VLMJoystickUser(
            args, config, IDS[target_index], names[target_index],
            visual_observer=lambda target_name, phase: render_operator_view(
                env, names, target_name, phase),
            seed=seed)
    else:
        user = LLMJoystickUser(
            args.provider, args, config, IDS[target_index], names[target_index], seed=seed)
    user.reset(np.asarray(observation["ee_position"][:2], dtype=float))

    belief = np.ones(len(names), dtype=np.float64) / len(names)
    phase = "intent_control"
    commit_candidate = None
    commit_elapsed = 0.0
    selected_index = None
    first_correct_confident_sec = None
    wrong_confident_steps = 0
    fine_adjustment_elapsed = 0.0
    time_sec = 0.0
    path_length = 0.0
    joystick_effort = 0.0
    collision = ik_failure = dangerous = False
    reached = confirmed = timeout = False
    failure = None
    trajectory = []

    if not start_info["ok"]:
        failure = "start_setup_failure"
    else:
        max_steps = int(math.ceil(args.max_episode_sec / dt))
        for step_index in range(1, max_steps + 1):
            phase_at_start = phase
            committed_this_step = False
            ee = np.asarray(observation["ee_position"], dtype=np.float64)
            object_positions = (
                ee[None, :] + np.asarray(observation["objects_relative"], dtype=float)
                [:len(names), :3])
            goals = object_positions.copy()
            goals[:, 2] += env.goal_hover_m
            top, confidence, margin = prediction(belief)
            human = np.zeros(3, dtype=np.float64)
            debug = {"mode": phase}

            if phase == "intent_control":
                velocity_xy = user.intent_velocity(
                    ee[:2], layout_xy[target_index], time_sec)
                fraction = min(1.0, float(np.linalg.norm(velocity_xy)) /
                               max(config.user_speed_mps, 1e-12))
                human[:2] = unit(velocity_xy) * env.max_action_m * fraction
                if np.linalg.norm(human[:2]) > 1e-12:
                    if algorithm == "nearest_direction":
                        belief = nearest_direction_belief(
                            ee[:2], layout_xy, human[:2], config.rationality)
                    else:
                        belief = update_belief(
                            belief, ee[:2], layout_xy, human[:2],
                            config.rationality, config.belief_stickiness)
                top, confidence, margin = prediction(belief)
                confident = (confidence >= config.intent_confidence_threshold
                             and margin >= config.intent_margin_threshold)
                if confident and top == target_index and first_correct_confident_sec is None:
                    first_correct_confident_sec = time_sec
                wrong_confident_steps += int(confident and top != target_index)
                if confident:
                    if commit_candidate == top:
                        commit_elapsed += dt
                    else:
                        commit_candidate = top
                        commit_elapsed = dt
                    if commit_elapsed >= config.commit_delay_sec:
                        selected_index = top
                        committed_this_step = True
                else:
                    commit_candidate = None
                    commit_elapsed = 0.0

                if algorithm in ("bayesian", "nearest_direction"):
                    action, debug = bayesian_action(
                        ee, goals, belief, human, config, env.max_action_m)
                    if algorithm == "nearest_direction":
                        debug["decoder"] = "memoryless_nearest_direction"
                elif algorithm == "pomdp_learned_q":
                    try:
                        action, debug = qmdp_action(
                            observation, env, backend, belief, human, args)
                    except LearnedQBackendError as exc:
                        failure = "learned_q:{}".format(exc)
                        break
                else:
                    raise ValueError("unknown algorithm {}".format(algorithm))
                joystick_effort += float(np.linalg.norm(human[:2]))

            elif phase == "auto_pregrasp":
                delta = goals[selected_index] - ee
                action = unit(delta) * min(float(np.linalg.norm(delta)), env.max_action_m)
                debug = {"mode": "automatic_pregrasp", "selected_index": selected_index}

            elif phase == "fine_adjustment":
                target_xy = layout_xy[selected_index]
                xy_error = float(np.linalg.norm(target_xy - ee[:2]))
                if xy_error <= config.user_alignment_tolerance_m:
                    user.confirm_requested = False
                    user.update_confirmation(ee[:2], target_xy)
                    if user.confirm_requested:
                        confirmed = True
                        phase = "automatic_grasp"
                        break
                velocity_xy = user.correction_velocity(ee[:2], target_xy)
                fraction = min(1.0, float(np.linalg.norm(velocity_xy)) /
                               max(config.user_speed_mps, 1e-12))
                human[:2] = unit(velocity_xy) * env.max_action_m * fraction
                limit = min(
                    args.fine_adjustment_max_step_m,
                    args.fine_adjustment_error_fraction * xy_error)
                action = human.copy()
                if np.linalg.norm(action[:2]) > limit > 0.0:
                    action[:2] *= limit / np.linalg.norm(action[:2])
                action[2] = 0.0
                joystick_effort += float(np.linalg.norm(human[:2]))
                debug = {"mode": "guarded_fine_adjustment", "xy_error_m": xy_error}

            observation, _, env_reached, truncated, info = env.step(action)
            executed = np.asarray(info["executed_ee_delta_xyz"], dtype=float)
            path_length += float(np.linalg.norm(executed))
            collision = bool(collision or info["collision"])
            ik_failure = bool(ik_failure or not info["ik_valid"])
            dangerous = bool(dangerous or info["dangerous_joint_motion"])
            time_sec += dt
            if phase_at_start == "fine_adjustment":
                fine_adjustment_elapsed += dt

            if committed_this_step:
                phase = "auto_pregrasp"
            elif phase_at_start == "auto_pregrasp":
                selected_goal = goals[selected_index]
                distance = float(np.linalg.norm(
                    selected_goal - np.asarray(observation["ee_position"], dtype=float)))
                xy_error = float(np.linalg.norm(
                    layout_xy[selected_index]
                    - np.asarray(observation["ee_position"][:2], dtype=float)))
                if distance <= env.goal_radius_m and xy_error <= args.bridge_entry_xy_m:
                    reached = True
                    phase = "fine_adjustment"

            trajectory.append({
                "step": step_index, "time_sec": time_sec, "phase": phase_at_start,
                "belief": belief.tolist(), "top_intent": top,
                "confidence": confidence, "margin": margin,
                "human_action_xyz": human.tolist(),
                "executed_request_xyz": np.asarray(action, dtype=float).tolist(),
                "selected_index": selected_index, "debug": debug,
            })
            if (committed_this_step and selected_index != target_index
                    and bool(getattr(args, "terminate_on_wrong_commit", False))):
                failure = "wrong_commit"
                break
            fine_limit = float(getattr(args, "fine_adjustment_timeout_sec", 0.0) or 0.0)
            if (phase_at_start == "fine_adjustment" and fine_limit > 0.0
                    and fine_adjustment_elapsed >= fine_limit):
                failure = "fine_adjustment_timeout"
                break
            if truncated:
                timeout = True
                failure = "timeout"
                break

        if failure is None and not confirmed:
            timeout = True
            failure = "timeout"

    intent_correct = selected_index == target_index
    task_success = bool(
        intent_correct and reached and confirmed and not collision
        and not ik_failure and not dangerous)
    if confirmed:
        time_sec += args.grasp_duration_sec + args.lift_duration_sec
    if not task_success and failure is None:
        failure = "wrong_commit" if not intent_correct else "unsafe_or_unreached"
    return {
        "condition": condition, "algorithm": algorithm,
        "target_index": target_index, "target_id": IDS[target_index],
        "target_name": names[target_index], "repetition": repetition, "seed": seed,
        "intent_correct": intent_correct, "selected_index": selected_index,
        "task_success": task_success, "pregrasp_reached": reached,
        "x_confirmed": confirmed, "completion_time_sec": time_sec,
        "first_correct_confident_sec": first_correct_confident_sec,
        "wrong_confident_time_sec": wrong_confident_steps * dt,
        "path_length_m": path_length, "joystick_effort_step_m": joystick_effort,
        "final_belief": belief.tolist(), "final_confidence": float(np.max(belief)),
        "collision": collision, "ik_failure": ik_failure,
        "dangerous_joint_motion": dangerous, "timeout": timeout,
        "failure": failure, "steps": len(trajectory),
        "llm_decisions": user.history, "trajectory": trajectory,
    }


def summarize(rows, conditions=None):
    if conditions is None:
        conditions = sorted({r["condition"] for r in rows})
    result = {}
    for algorithm in sorted({r["algorithm"] for r in rows}):
        result[algorithm] = {}
        for condition in conditions:
            selected = [r for r in rows if r["algorithm"] == algorithm and r["condition"] == condition]
            if not selected:
                result[algorithm][condition] = {"episodes": 0}
                continue
            first = [r["first_correct_confident_sec"] for r in selected
                     if r["first_correct_confident_sec"] is not None]
            result[algorithm][condition] = {
                "episodes": len(selected),
                "task_success_rate": float(np.mean([r["task_success"] for r in selected])),
                "commit_accuracy": float(np.mean([r["intent_correct"] for r in selected])),
                "correct_confident_rate": len(first) / len(selected),
                "mean_first_correct_confident_sec_observed": float(np.mean(first)) if first else None,
                "mean_completion_time_sec": float(np.mean([r["completion_time_sec"] for r in selected])),
                "mean_path_length_m": float(np.mean([r["path_length_m"] for r in selected])),
                "mean_wrong_confident_time_sec": float(np.mean([r["wrong_confident_time_sec"] for r in selected])),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("heuristic", "openai", "openai_vision"),
                        default="openai")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="low")
    parser.add_argument("--visual-frame-dir", default=None)
    parser.add_argument("--visual-frame-limit", type=int, default=0)
    parser.add_argument("--terminate-on-wrong-commit", action="store_true")
    parser.add_argument("--algorithms", default="bayesian,pomdp_learned_q")
    parser.add_argument("--noise-profile", default="real_user")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--random-layout-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20262001)
    parser.add_argument("--max-episode-sec", type=float, default=30.0)
    parser.add_argument("--plate-start-hover-m", type=float, default=0.12)
    parser.add_argument("--action-directions", type=int, default=8)
    parser.add_argument("--deviation-weight", type=float, default=0.05)
    parser.add_argument("--assistance-blend", type=float, default=0.35)
    parser.add_argument("--guard-angle-deg", type=float, default=60.0)
    parser.add_argument("--bridge-entry-xy-m", type=float, default=0.018)
    parser.add_argument("--fine-adjustment-max-step-m", type=float, default=0.004)
    parser.add_argument("--fine-adjustment-error-fraction", type=float, default=0.50)
    parser.add_argument("--fine-adjustment-timeout-sec", type=float, default=0.0)
    parser.add_argument("--grasp-duration-sec", type=float, default=1.2)
    parser.add_argument("--lift-duration-sec", type=float, default=0.8)
    parser.add_argument("--decision-cache", required=True)
    parser.add_argument("--decision-cache-resolution-m", type=float, default=0.002)
    parser.add_argument("--checkpoint", default=str(ROOT / "results/learned_q/sandwich_goal_q_real_starts.pt"))
    parser.add_argument("--scene-xml", default=str(ROOT / "src/assets/scene_sandwich_training.xml"))
    parser.add_argument("--optimized-layout", default=str(ROOT / "results/sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--random-manifest", default=str(ROOT / "results/heldout_random_layouts_7cm_v1/manifest.json"))
    parser.add_argument("--comparison-layout", default=None,
                        help="Fixed comparison layout JSON; bypasses --random-manifest")
    parser.add_argument("--comparison-layout-key", default="initial_positions")
    parser.add_argument("--comparison-condition", default="baseline")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.api_usage = {
        "requests": 0, "input_tokens": 0,
        "cached_input_tokens": 0, "output_tokens": 0,
    }

    algorithms = [x.strip() for x in args.algorithms.split(",") if x.strip()]
    if not algorithms or not set(algorithms).issubset(
            {"nearest_direction", "bayesian", "pomdp_learned_q"}):
        raise ValueError("invalid algorithms")
    cache_path = Path(args.decision_cache).expanduser().resolve()
    if cache_path.exists():
        payload = json.load(open(cache_path, encoding="utf-8"))
        args.decision_cache = dict(payload.get("decisions", payload))
    else:
        args.decision_cache = {}

    if args.comparison_layout:
        comparison_path = Path(args.comparison_layout).expanduser().resolve()
        comparison_condition = str(args.comparison_condition)
        if comparison_condition == "optimized":
            raise ValueError("comparison condition cannot be 'optimized'")
        comparison_xy = load_xy(comparison_path, args.comparison_layout_key)
    else:
        manifest = json.load(open(args.random_manifest, encoding="utf-8"))
        item = manifest["layouts"][args.random_layout_index]
        comparison_path = (Path(args.random_manifest).parent / item["file"]).resolve()
        comparison_condition = "random"
        comparison_xy = load_xy(comparison_path, "initial_positions")
    conditions = ("optimized", comparison_condition)
    layouts = {
        "optimized": load_xy(args.optimized_layout, "optimized_positions"),
        comparison_condition: comparison_xy,
    }
    names = ("bread_bottom", "beef_patty", "tomato", "onion",
             "cheese", "bread_top", "lettuce")
    env = SawyerGoalQEnv(
        scene_xml=args.scene_xml, object_names=names, max_episode_steps=10000,
        workspace_bounds=((0.30, 0.82), (-0.30, 0.30)),
        min_object_separation_m=0.012, randomize_layout=False, seed=args.seed)
    backend = LearnedQBackend(args.checkpoint)
    experiment_dt_sec = float(env.model.opt.timestep) * env.frame_skip

    output = Path(args.output).resolve()
    rows = []
    if args.resume and output.exists():
        rows = list(json.load(open(output, encoding="utf-8")).get("episodes", []))
    completed = {(r["algorithm"], r["condition"], r["target_index"], r["repetition"])
                 for r in rows}

    def report():
        uncached_input = max(
            0, args.api_usage["input_tokens"]
            - args.api_usage["cached_input_tokens"])
        estimated_cost_usd = (
            uncached_input * 0.25
            + args.api_usage["cached_input_tokens"] * 0.025
            + args.api_usage["output_tokens"] * 2.00
        ) / 1_000_000.0
        return {
            "schema_version": 1,
            "design": "standardized MuJoCo workspace optimization comparison",
            "random_layout_index": args.random_layout_index,
            "random_layout": str(comparison_path),
            "comparison_condition": comparison_condition,
            "comparison_layout": str(comparison_path),
            "noise_profile": args.noise_profile,
            "dt_sec": experiment_dt_sec,
            "api_usage_this_run": args.api_usage,
            "estimated_api_cost_usd_this_run": estimated_cost_usd,
            "pricing_usd_per_million_tokens": {
                "input": 0.25, "cached_input": 0.025, "output": 2.00,
            },
            "decision_cache_entries": len(args.decision_cache),
            "summary": summarize(rows, conditions), "episodes": rows,
        }

    def checkpoint():
        save_json_atomic(output, report())
        save_json_atomic(cache_path, {
            "schema_version": 1,
            "resolution_m": args.decision_cache_resolution_m,
            "model": args.model,
            "decisions": args.decision_cache,
        })

    try:
        for repetition in range(args.repetitions):
            for target_index in range(len(names)):
                episode_seed = args.seed + target_index * 1000 + repetition
                for algorithm in algorithms:
                    for condition in conditions:
                        key = (algorithm, condition, target_index, repetition)
                        if key in completed:
                            continue
                        row = run_episode(
                            env, backend, layouts[condition], condition, algorithm,
                            target_index, repetition, episode_seed, args, names)
                        rows.append(row)
                        completed.add(key)
                        checkpoint()
                        print("rep={} target={} {} {} success={} intent={} time={:.2f}".format(
                            repetition, IDS[target_index], algorithm, condition,
                            row["task_success"], row["intent_correct"],
                            row["completion_time_sec"]), flush=True)
    finally:
        env.close()
        checkpoint()
    print(json.dumps({"output": str(output), "summary": summarize(rows, conditions)}, indent=2))


if __name__ == "__main__":
    main()
