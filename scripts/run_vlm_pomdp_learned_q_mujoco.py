#!/usr/bin/env python3
"""Paired MuJoCo pilot: VLM joystick + POMDP belief + learned-Q assistance."""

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
from learned_q.model import flatten_observation
from learned_q.online_backend import LearnedQBackend, LearnedQBackendError
from run_llm_sa_closed_loop_pilot import LLMJoystickUser
from shared_autonomy.headless_virtual_user_sim import clamp_planar_angle


IDS = ("30", "31", "32", "33", "34", "35", "36")


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm <= 1e-12 else vector / norm


def load_xy(path, key):
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    positions = payload[key]
    return np.asarray([positions[item]["xy"] for item in IDS], dtype=np.float64)


def update_belief(belief, ee_xy, goal_xy, human_xy, rationality, stickiness):
    if float(np.linalg.norm(human_xy)) <= 1e-12:
        return belief
    direction = unit(human_xy)
    likelihood = np.asarray([
        math.exp(rationality * float(np.dot(direction, unit(goal - ee_xy))))
        for goal in goal_xy
    ])
    uniform = np.ones(len(belief), dtype=np.float64) / len(belief)
    posterior = (stickiness * belief + (1.0 - stickiness) * uniform) * likelihood
    return posterior / max(float(posterior.sum()), 1e-12)


def goal_conditioned_states(observation, env):
    ee = np.asarray(observation["ee_position"], dtype=np.float32)
    object_positions = (
        ee[None, :] + np.asarray(observation["objects_relative"], dtype=np.float32)[:len(env.object_names), :3]
    )
    rows = []
    for position in object_positions:
        goal = position.copy()
        goal[2] += env.goal_hover_m
        hypothetical = dict(observation)
        hypothetical["goal_position"] = goal
        hypothetical["goal_relative"] = goal - ee
        rows.append(flatten_observation(hypothetical))
    return np.asarray(rows, dtype=np.float32), object_positions


def candidate_actions(human, goal_positions, ee, step, directions):
    rows = [np.zeros(3), human]
    for index in range(directions):
        theta = 2.0 * math.pi * index / directions
        rows.append(np.asarray([math.cos(theta), math.sin(theta), 0.0]) * step)
    rows.extend(unit(goal - ee) * step for goal in goal_positions)
    unique = []
    for row in rows:
        row = np.asarray(row, dtype=np.float64)
        if not any(np.linalg.norm(row - old) < 1e-6 for old in unique):
            unique.append(row)
    return np.asarray(unique, dtype=np.float32)


def run_episode(env, backend, layout_xy, condition, assistance_mode,
                target_index, seed, args, names):
    observation, reset_info = env.reset(
        seed=seed, options={"goal_index": target_index, "object_xy": layout_xy})
    plate = env.body_position("plate")
    plate[2] += args.plate_start_hover_m
    observation, start_info = env.prepare_start(target_position=plate)
    config = make_config(args.noise_profile)
    config.dt = float(env.model.opt.timestep) * env.frame_skip
    user = LLMJoystickUser(
        args.provider, args, config, IDS[target_index], names[target_index], seed=seed)
    user.reset(np.asarray(observation["ee_position"][:2], dtype=float))
    belief = np.ones(len(names), dtype=np.float64) / len(names)
    elapsed = 0.0
    logs = []
    path_length = 0.0
    collision = ik_failure = dangerous = guard_count = False
    reached = confirmed = timeout = False
    fine_adjustment = False
    failure = None

    if not start_info["ok"]:
        failure = "start_setup_failure"
    else:
        for step_index in range(1, args.max_episode_steps + 1):
            ee = np.asarray(observation["ee_position"], dtype=np.float64)
            target_xy = layout_xy[target_index]
            xy_error = float(np.linalg.norm(target_xy - ee[:2]))
            if fine_adjustment and xy_error <= config.user_alignment_tolerance_m:
                user.confirm_requested = False
                user.update_confirmation(ee[:2], target_xy)
                confirmed = bool(user.confirm_requested)
                if confirmed:
                    break
            velocity_xy = (
                user.correction_velocity(ee[:2], target_xy)
                if fine_adjustment
                else user.intent_velocity(ee[:2], target_xy, elapsed)
            )
            human = np.zeros(3, dtype=np.float64)
            speed_fraction = min(1.0, float(np.linalg.norm(velocity_xy)) /
                                 max(config.user_speed_mps, 1e-12))
            human[:2] = unit(velocity_xy) * env.max_action_m * speed_fraction
            if not fine_adjustment:
                belief = update_belief(
                    belief, ee[:2], layout_xy, human[:2],
                    config.rationality, config.belief_stickiness)

            if fine_adjustment or assistance_mode == "vlm_only":
                selected = human.copy()
                assisted = human.copy()
                diagnostics = {"mode": (
                    "manual_fine_adjustment" if fine_adjustment else "vlm_only")}
                selected_index = 0
                selected_cost = None
                guard_triggered = False
                pre_angle = 0.0
            else:
                raw_states, object_positions = goal_conditioned_states(observation, env)
                actions = candidate_actions(
                    human, object_positions + np.asarray([0.0, 0.0, env.goal_hover_m]),
                    ee, env.max_action_m, args.action_directions)
                if assistance_mode == "learned_qmdp":
                    try:
                        q_costs, diagnostics = backend.evaluate(raw_states, actions)
                    except LearnedQBackendError as exc:
                        failure = "learned_q:{}".format(exc)
                        break
                    expected = belief @ q_costs
                elif assistance_mode == "analytical_qmdp":
                    next_positions = ee[None, None, :] + actions[None, :, :]
                    goal_positions = object_positions.copy()
                    goal_positions[:, 2] += env.goal_hover_m
                    q_costs = np.linalg.norm(
                        goal_positions[:, None, :] - next_positions, axis=2)
                    expected = belief @ q_costs
                    diagnostics = {
                        "mode": "analytical_qmdp",
                        "goal_count": len(goal_positions),
                        "action_count": len(actions),
                    }
                else:
                    raise ValueError("unknown assistance mode {}".format(assistance_mode))
                expected += args.deviation_weight * np.linalg.norm(
                    actions - human[None, :], axis=1) / env.max_action_m
                selected_index = int(np.argmin(expected))
                selected = actions[selected_index].astype(np.float64)
                selected_cost = float(expected[selected_index])
                assisted = (1.0 - args.assistance_blend) * human + args.assistance_blend * selected
                guarded_xy, guard_triggered, pre_angle = clamp_planar_angle(
                    human[:2], assisted[:2], args.guard_angle_deg)
                assisted[:2] = guarded_xy
            pre_bridge_action = assisted.copy()
            fine_adjustment_limited = False
            if fine_adjustment:
                # The VLM emits joystick intent, not a precision Cartesian step.
                # Near pregrasp, limit displacement both absolutely and relative
                # to the remaining XY error to prevent overshoot/oscillation.
                fine_step_limit = min(
                    args.fine_adjustment_max_step_m,
                    args.fine_adjustment_error_fraction * xy_error,
                )
                planar_norm = float(np.linalg.norm(assisted[:2]))
                if planar_norm > fine_step_limit > 0.0:
                    assisted[:2] *= fine_step_limit / planar_norm
                    fine_adjustment_limited = True
                assisted[2] = 0.0
            norm = float(np.linalg.norm(assisted))
            if norm > env.max_action_m:
                assisted *= env.max_action_m / norm

            observation, _, terminated, truncated, info = env.step(assisted)
            executed = np.asarray(info["executed_ee_delta_xyz"], dtype=float)
            path_length += float(np.linalg.norm(executed))
            collision = bool(collision or info["collision"])
            ik_failure = bool(ik_failure or not info["ik_valid"])
            dangerous = bool(dangerous or info["dangerous_joint_motion"])
            guard_count += int(guard_triggered)
            logs.append({
                "step": step_index,
                "belief": belief.tolist(),
                "top_intent": int(np.argmax(belief)),
                "human_action_xyz": human.tolist(),
                "learned_q_action_xyz": selected.tolist(),
                "executed_request_xyz": assisted.tolist(),
                "pre_bridge_action_xyz": pre_bridge_action.tolist(),
                "fine_adjustment": bool(fine_adjustment),
                "fine_adjustment_limited": bool(fine_adjustment_limited),
                "goal_distance_m": float(info["goal_distance_m"]),
                "expected_q_cost": selected_cost,
                "guard_triggered": bool(guard_triggered),
                "pre_guard_angle_deg": float(pre_angle),
                "q_diagnostics": diagnostics,
            })
            elapsed += config.dt
            if terminated:
                reached = True
                after_xy_error = float(np.linalg.norm(
                    target_xy - np.asarray(observation["ee_position"][:2], dtype=float)))
                if after_xy_error <= args.bridge_entry_xy_m:
                    fine_adjustment = True
            if truncated:
                timeout = True
                failure = "timeout"
                break

        if reached and not confirmed and failure is None:
            failure = "no_x_confirmation"

    success = bool(reached and confirmed and not collision and not ik_failure and not dangerous)
    if not success and failure is None:
        if collision:
            failure = "collision"
        elif ik_failure:
            failure = "ik_failure"
        elif dangerous:
            failure = "dangerous_joint_motion"
        elif not reached:
            failure = "pregrasp_not_reached"
        elif not confirmed:
            failure = "no_x_confirmation"
    return {
        "condition": condition,
        "assistance_mode": assistance_mode,
        "target_index": target_index,
        "target_id": IDS[target_index],
        "target_name": names[target_index],
        "seed": seed,
        "success": success,
        "pregrasp_reached": reached,
        "x_confirmed": confirmed,
        "automatic_grasp_proxy_success": success,
        "failure": failure,
        "steps": len(logs),
        "elapsed_sec": elapsed,
        "path_length_m": path_length,
        "collision": collision,
        "ik_failure": ik_failure,
        "dangerous_joint_motion": dangerous,
        "timeout": timeout,
        "start_setup": start_info,
        "final_belief": belief.tolist(),
        "final_intent": int(np.argmax(belief)),
        "intent_correct": int(np.argmax(belief)) == target_index,
        "guard_trigger_count": int(guard_count),
        "llm_decisions": user.history,
        "trajectory": logs,
        "reset_info": reset_info,
    }


def summarize(rows):
    output = {}
    for mode in sorted(set(row["assistance_mode"] for row in rows)):
        output[mode] = {}
        for condition in ("optimized", "random"):
            selected = [row for row in rows if (
                row["condition"] == condition and row["assistance_mode"] == mode)]
            if not selected:
                output[mode][condition] = {"episodes": 0}
                continue
            output[mode][condition] = {
                "episodes": len(selected),
                "success_rate": float(np.mean([row["success"] for row in selected])),
                "pregrasp_rate": float(np.mean([row["pregrasp_reached"] for row in selected])),
                "intent_accuracy": float(np.mean([row["intent_correct"] for row in selected])),
                "mean_steps": float(np.mean([row["steps"] for row in selected])),
                "mean_path_length_m": float(np.mean([row["path_length_m"] for row in selected])),
                "collision_rate": float(np.mean([row["collision"] for row in selected])),
                "dangerous_motion_rate": float(np.mean([
                    row["dangerous_joint_motion"] for row in selected])),
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    parser.add_argument("--noise-profile", default="llm_direct")
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--random-layout-index", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=80)
    parser.add_argument("--plate-start-hover-m", type=float, default=0.12)
    parser.add_argument("--action-directions", type=int, default=8)
    parser.add_argument("--deviation-weight", type=float, default=0.05)
    parser.add_argument("--assistance-blend", type=float, default=0.35)
    parser.add_argument(
        "--assistance-modes", default="vlm_only,analytical_qmdp,learned_qmdp",
        help="Comma-separated subset of vlm_only,analytical_qmdp,learned_qmdp")
    parser.add_argument("--guard-angle-deg", type=float, default=60.0)
    parser.add_argument("--bridge-entry-xy-m", type=float, default=0.018,
                        help="XY error required before disabling QMDP for fine adjustment")
    parser.add_argument("--fine-adjustment-max-step-m", type=float, default=0.004)
    parser.add_argument("--fine-adjustment-error-fraction", type=float, default=0.50)
    parser.add_argument("--decision-cache", default="",
                        help="Persistent JSON cache for deterministic VLM state decisions")
    parser.add_argument("--decision-cache-resolution-m", type=float, default=0.002)
    parser.add_argument("--checkpoint", default=str(ROOT / "results/learned_q/sandwich_goal_q_real_starts.pt"))
    parser.add_argument("--scene-xml", default=str(ROOT / "src/assets/scene_sandwich_training.xml"))
    parser.add_argument("--optimized-layout", default=str(ROOT / "results/sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--random-manifest", default=str(ROOT / "results/heldout_random_layouts_7cm_v1/manifest.json"))
    parser.add_argument("--output", default=str(ROOT / "results/learned_q/vlm_pomdp_learned_q_mujoco_smoke_v1/report.json"))
    parser.add_argument("--resume", action="store_true",
                        help="Resume an incomplete report and skip completed episode keys")
    args = parser.parse_args()
    cache_path = Path(args.decision_cache).expanduser().resolve() if args.decision_cache else None
    if cache_path is not None and cache_path.exists():
        with open(cache_path, encoding="utf-8") as handle:
            cache_payload = json.load(handle)
        args.decision_cache = dict(cache_payload.get("decisions", cache_payload))
    elif cache_path is not None:
        args.decision_cache = {}
    else:
        args.decision_cache = None
    assistance_modes = [item.strip() for item in args.assistance_modes.split(",") if item.strip()]
    allowed_modes = {"vlm_only", "analytical_qmdp", "learned_qmdp"}
    if not assistance_modes or not set(assistance_modes).issubset(allowed_modes):
        raise ValueError("invalid --assistance-modes {}".format(args.assistance_modes))

    with open(args.random_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    entry = manifest["layouts"][args.random_layout_index]
    random_path = Path(args.random_manifest).parent / entry["file"]
    layouts = {
        "optimized": load_xy(args.optimized_layout, "optimized_positions"),
        "random": load_xy(random_path, "initial_positions"),
    }
    names = (
        "bread_bottom", "beef_patty", "tomato", "onion",
        "cheese", "bread_top", "lettuce",
    )
    env = SawyerGoalQEnv(
        scene_xml=args.scene_xml,
        object_names=names,
        max_episode_steps=args.max_episode_steps,
        workspace_bounds=((0.30, 0.82), (-0.30, 0.30)),
        min_object_separation_m=0.012,
        randomize_layout=False,
        seed=args.seed,
    )
    backend = LearnedQBackend(args.checkpoint)
    if backend.object_names and list(names) != backend.object_names:
        raise RuntimeError("checkpoint object order does not match scene")
    output = Path(args.output).resolve()
    rows = []
    if args.resume and output.exists():
        with open(output, encoding="utf-8") as handle:
            rows = list(json.load(handle).get("episodes", []))
    completed = {
        (row["assistance_mode"], row["condition"], int(row["target_index"]))
        for row in rows
    }

    def save_cache():
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({
                "schema_version": 1,
                "resolution_m": args.decision_cache_resolution_m,
                "model": args.model,
                "decisions": args.decision_cache,
            }, handle, indent=2, sort_keys=True)
        os.replace(str(temporary), str(cache_path))

    def build_report():
        return {
            "schema_version": 1,
            "experiment": "paired VLM-only vs analytical-QMDP vs learned-Q QMDP in MuJoCo",
            "grasp_semantics": "safe pregrasp reach plus VLM X confirmation; automatic grasp is a proxy",
            "provider": args.provider,
            "model": args.model,
            "noise_profile": args.noise_profile,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "optimized_layout": str(Path(args.optimized_layout).resolve()),
            "random_layout": str(random_path.resolve()),
            "random_layout_index": args.random_layout_index,
            "parameters": {
                key: value for key, value in vars(args).items()
                if key != "decision_cache"
            },
            "decision_cache": {
                "path": str(cache_path) if cache_path is not None else None,
                "entries": len(args.decision_cache) if args.decision_cache is not None else 0,
                "hits": sum(int(x.get("cache_hit", False)) for e in rows for x in e["llm_decisions"]),
                "misses": sum(int(not x.get("cache_hit", False)) for e in rows for x in e["llm_decisions"]),
            },
            "summary": summarize(rows),
            "episodes": rows,
        }

    def save_report():
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(build_report(), handle, indent=2, sort_keys=True)
        os.replace(str(temporary), str(output))
    try:
        for target_index in range(len(names)):
            paired_seed = args.seed + target_index
            for assistance_mode in assistance_modes:
                for condition in ("optimized", "random"):
                    episode_key = (assistance_mode, condition, target_index)
                    if episode_key in completed:
                        print("resume skip {} {} target={}".format(
                            assistance_mode, condition, IDS[target_index]), flush=True)
                        continue
                    row = run_episode(
                        env, backend, layouts[condition], condition, assistance_mode,
                        target_index, paired_seed, args, names)
                    rows.append(row)
                    completed.add(episode_key)
                    save_cache()
                    save_report()
                    print("{} {} target={} success={} steps={} failure={}".format(
                        assistance_mode, condition, IDS[target_index], row["success"],
                        row["steps"], row["failure"]), flush=True)
    finally:
        env.close()
        save_cache()
    report = build_report()
    save_report()
    print(json.dumps({"summary": report["summary"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
