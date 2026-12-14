#!/usr/bin/env python3
"""Run an LLM joystick user through the headless Bayesian/POMDP SA loop."""

import argparse
import json
import math
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from compare_headless_sa_layouts import make_config
from llm_virtual_user_predict_one import heuristic_action, openai_action
from shared_autonomy.headless_virtual_user_sim import legacy_layout_to_headless, simulate_episode


class LLMJoystickUser:
    requires_explicit_confirmation = True

    def __init__(self, provider, args, config, target_id, target_name, seed=0):
        self.provider = provider
        self.args = args
        self.config = config
        self.target_id = target_id
        self.target_name = target_name
        self.rng = np.random.default_rng(seed)
        self.history = []
        self.action = None
        self.hold_remaining = 0.0
        self.confirm_requested = False
        self.decision_index = 0
        self.direction_bias = 0.0
        self.direction_noise = 0.0
        self.speed_scale = 1.0
        self.reaction_delay = 0.0
        self.pause_remaining = 0.0

    def reset(self, start):
        self.history = []
        self.action = None
        self.hold_remaining = 0.0
        self.confirm_requested = False
        self.decision_index = 0
        self.direction_bias = self.rng.normal(0.0, self.config.user_direction_bias_sigma_rad)
        self.direction_noise = 0.0
        self.speed_scale = max(0.25, self.rng.normal(1.0, self.config.user_speed_cv))
        self.reaction_delay = max(0.0, self.rng.normal(
            self.config.reaction_delay_mean_sec, self.config.reaction_delay_sigma_sec))
        self.pause_remaining = 0.0

    def _decide(self, state, target, phase):
        distance = float(np.linalg.norm(np.asarray(target) - np.asarray(state)))
        relative = np.asarray(target, dtype=float) - np.asarray(state, dtype=float)
        observation = {
            "decision_index": self.decision_index,
            "phase": phase,
            "target_id": self.target_id,
            "target_name": self.target_name,
            "gripper_xy": np.asarray(state, dtype=float).tolist(),
            "target_xy": np.asarray(target, dtype=float).tolist(),
            "target_relative_xy": relative.tolist(),
            "target_distance_m": distance,
            "recent_actions": self.history[-4:],
        }
        decision_cache = getattr(self.args, "decision_cache", None)
        cache_resolution = max(
            float(getattr(self.args, "decision_cache_resolution_m", 0.002)), 1e-6)
        if phase != "intent_control":
            cache_resolution = min(cache_resolution, 0.002)
        cache_key = None
        cache_hit = False
        if decision_cache is not None:
            relative_bin = np.rint(relative / cache_resolution).astype(int).tolist()
            cache_key = json.dumps({
                "schema": 1,
                "policy_version": "vlm_joystick_v5_geometry_only",
                "provider": self.provider,
                "model": getattr(self.args, "model", ""),
                "phase": phase,
                "relative_xy_bin": relative_bin,
                "resolution_m": cache_resolution,
            }, sort_keys=True, separators=(",", ":"))
        if cache_key is not None and cache_key in decision_cache:
            action = dict(decision_cache[cache_key])
            cache_hit = True
        else:
            # Cached operation intentionally uses a Markov observation. History
            # would make identical physical states map to different API prompts.
            if decision_cache is not None:
                observation["recent_actions"] = []
            action = (heuristic_action(observation) if self.provider == "heuristic"
                      else openai_action(observation, self.args))
            if cache_key is not None:
                decision_cache[cache_key] = dict(action)
        action = dict(action)
        protocol_override = False
        if phase == "pregrasp_confirmation" and distance <= 0.012:
            # X confirmation is a hard experiment protocol requirement. Keep the
            # raw VLM policy for motion, but prevent an aligned virtual user from
            # moving away instead of confirming the automatic grasp.
            protocol_override = not bool(action.get("press_x", False))
            action.update({
                "joystick_x": 0.0,
                "joystick_y": 0.0,
                "magnitude": 0.0,
                "press_x": True,
            })
        self.action = action
        self.hold_remaining = max(self.config.dt, float(action["hold_sec"]))
        self.confirm_requested = bool(action["press_x"])
        row = {
            "decision": self.decision_index, "phase": phase,
            "distance_m": distance, "action": action,
            "protocol_override": protocol_override,
            "cache_hit": cache_hit,
            "cache_key": cache_key,
        }
        self.history.append(row)
        self.decision_index += 1

    def _velocity(self, state, target, phase, elapsed=None):
        if phase == "intent_control" and elapsed is not None and elapsed < self.reaction_delay:
            return np.zeros(2)
        if self.pause_remaining > 0.0:
            self.pause_remaining = max(0.0, self.pause_remaining - self.config.dt)
            return np.zeros(2)
        if (self.config.pause_probability_per_sec > 0.0
                and self.rng.random() < self.config.pause_probability_per_sec * self.config.dt):
            self.pause_remaining = max(0.0, self.rng.normal(
                self.config.pause_duration_mean_sec, self.config.pause_duration_sigma_sec))
            return np.zeros(2)
        if self.action is None or self.hold_remaining <= 1e-12:
            self._decide(state, target, phase)
        self.hold_remaining -= self.config.dt
        direction = np.asarray([
            self.action["joystick_x"], self.action["joystick_y"]], dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return np.zeros(2)
        direction /= norm
        if phase == "intent_control" and self.rng.random() < self.config.lapse_probability:
            theta = self.rng.uniform(-math.pi, math.pi)
        else:
            theta = math.atan2(float(direction[1]), float(direction[0]))
            if phase == "intent_control":
                rho = float(np.clip(self.config.user_noise_correlation, 0.0, 0.999))
                innovation = self.rng.normal(0.0, self.config.user_direction_noise_rad)
                self.direction_noise = (rho * self.direction_noise
                                        + math.sqrt(1.0 - rho * rho) * innovation)
                theta += self.direction_bias + self.direction_noise
            else:
                theta += self.rng.normal(0.0, self.config.correction_noise_rad)
        noisy_direction = np.asarray([math.cos(theta), math.sin(theta)])
        return (noisy_direction * float(self.action["magnitude"])
                * self.config.user_speed_mps * self.speed_scale)

    def intent_velocity(self, state, goal, elapsed):
        return self._velocity(state, goal, "intent_control", elapsed=elapsed)

    def correction_velocity(self, state, ideal):
        return self._velocity(state, ideal, "pregrasp_adjustment")

    def update_confirmation(self, state, ideal):
        if not self.confirm_requested:
            self._decide(state, ideal, "pregrasp_confirmation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--position-key", choices=("initial_positions", "optimized_positions"),
                        default="optimized_positions")
    parser.add_argument("--target-id", default="32")
    parser.add_argument("--policy", choices=("bayesian", "pomdp"), default="bayesian")
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    parser.add_argument("--noise-profile", choices=("low", "realistic", "high", "llm_direct"), default="realistic")
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_sa_closed_loop_pilot.json"))
    args = parser.parse_args()

    with open(args.layout, encoding="utf-8") as handle:
        payload = json.load(handle)
    layout = legacy_layout_to_headless(payload, args.position_key)
    ids = [str(item["id"]) for item in layout["objects"]]
    if args.target_id not in ids:
        raise RuntimeError("target {} not in layout".format(args.target_id))
    target_index = ids.index(args.target_id)
    target_name = str(layout["objects"][target_index].get("name") or args.target_id)
    config = make_config(args.noise_profile)
    user = LLMJoystickUser(args.provider, args, config, args.target_id, target_name, seed=args.seed)
    result = simulate_episode(
        layout, target_index, args.policy, args.seed, config, user=user)
    report = {
        "layout": os.path.abspath(args.layout), "position_key": args.position_key,
        "target_id": args.target_id, "target_name": target_name,
        "provider": args.provider, "model": args.model, "policy": args.policy,
        "noise_profile": args.noise_profile, "seed": args.seed,
        "motor_noise": {
            "direction_bias_rad": user.direction_bias,
            "speed_scale": user.speed_scale,
            "reaction_delay_sec": user.reaction_delay,
        },
        "llm_decisions": user.history, "result": result,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({
        "grasp_success": result["grasp_success"],
        "selected_goal": result["selected_goal"],
        "completion_time_sec": result["completion_time_sec"],
        "llm_decisions": len(user.history),
        "output": os.path.abspath(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
