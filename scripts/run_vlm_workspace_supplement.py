#!/usr/bin/env python3
"""Image-only VLM joystick supplemental experiment across three layouts."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from learned_q import SawyerGoalQEnv
from learned_q.online_backend import LearnedQBackend
from run_standardized_workspace_mujoco import run_episode, save_json_atomic, summarize
from run_vlm_pomdp_learned_q_mujoco import IDS, load_xy


DEFAULT_LAYOUTS = (
    "naive_two_rows:{}:initial_positions".format(
        ROOT / "results" / "sandwich_layout_naive_lineup_score.json"),
    "current_optimized:{}:optimized_positions".format(
        ROOT / "results" / "sandwich_layout_local_angle_repair_seed6231.json"),
    "general_observability:{}:initial_positions".format(
        ROOT / "results" / "environment_observability_layouts_v1" / "random_layout_037.json"),
)


def parse_layout(specification):
    label, path, key = specification.split(":", 2)
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return label, path, key, load_xy(path, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-spec", action="append", default=[],
                        help="label:path:position_key; repeat for multiple layouts")
    parser.add_argument("--algorithms", default="bayesian,pomdp_learned_q")
    parser.add_argument("--target-indices", default="0,1,2,3,4,5,6")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026110301)
    parser.add_argument("--provider", choices=("openai_vision",), default="openai_vision")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"),
                        default="minimal")
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="low")
    parser.add_argument("--noise-profile", default="real_user")
    parser.add_argument("--max-api-requests", type=int, default=6000)
    parser.add_argument("--vlm-intent-min-hold-sec", type=float, default=0.6)
    parser.add_argument("--vlm-fine-min-hold-sec", type=float, default=0.24)
    parser.add_argument("--continue-after-wrong-commit", action="store_true",
                        help="By default, stop once a wrong intent is committed.")
    parser.add_argument("--max-episode-sec", type=float, default=30.0)
    parser.add_argument("--plate-start-hover-m", type=float, default=0.12)
    parser.add_argument("--action-directions", type=int, default=8)
    parser.add_argument("--deviation-weight", type=float, default=0.05)
    parser.add_argument("--assistance-blend", type=float, default=0.35)
    parser.add_argument("--guard-angle-deg", type=float, default=60.0)
    parser.add_argument("--bridge-entry-xy-m", type=float, default=0.018)
    parser.add_argument("--fine-adjustment-max-step-m", type=float, default=0.004)
    parser.add_argument("--fine-adjustment-error-fraction", type=float, default=0.50)
    parser.add_argument("--fine-adjustment-timeout-sec", type=float, default=5.0)
    parser.add_argument("--grasp-duration-sec", type=float, default=1.2)
    parser.add_argument("--lift-duration-sec", type=float, default=0.8)
    parser.add_argument("--checkpoint", default=str(
        ROOT / "results" / "learned_q" / "sandwich_goal_q_real_starts.pt"))
    parser.add_argument("--scene-xml", default=str(
        ROOT / "src" / "assets" / "scene_sandwich_training.xml"))
    parser.add_argument("--decision-cache", required=True)
    parser.add_argument("--visual-frame-dir", default=None)
    parser.add_argument("--visual-frame-limit", type=int, default=40)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.terminate_on_wrong_commit = not args.continue_after_wrong_commit

    specifications = args.layout_spec or list(DEFAULT_LAYOUTS)
    parsed = [parse_layout(value) for value in specifications]
    if len({item[0] for item in parsed}) != len(parsed):
        raise ValueError("layout labels must be unique")
    layouts = {label: xy for label, _, _, xy in parsed}
    layout_sources = {
        label: {"path": str(path), "position_key": key}
        for label, path, key, _ in parsed
    }
    algorithms = [value.strip() for value in args.algorithms.split(",") if value.strip()]
    valid_algorithms = {"bayesian", "pomdp_learned_q", "nearest_direction"}
    if not algorithms or not set(algorithms).issubset(valid_algorithms):
        raise ValueError("invalid algorithms: {}".format(algorithms))
    targets = [int(value) for value in args.target_indices.split(",") if value.strip()]
    if not targets or any(value < 0 or value >= len(IDS) for value in targets):
        raise ValueError("invalid target indices: {}".format(targets))

    args.api_usage = {
        "requests": 0, "input_tokens": 0,
        "cached_input_tokens": 0, "output_tokens": 0,
    }
    args.visual_frames_saved = 0
    cache_path = Path(args.decision_cache).expanduser().resolve()
    if cache_path.exists():
        payload = json.load(open(cache_path, encoding="utf-8"))
        args.decision_cache = dict(payload.get("decisions", payload))
    else:
        args.decision_cache = {}

    names = ("bread_bottom", "beef_patty", "tomato", "onion",
             "cheese", "bread_top", "lettuce")
    env = SawyerGoalQEnv(
        scene_xml=args.scene_xml, object_names=names, max_episode_steps=10000,
        workspace_bounds=((0.30, 0.82), (-0.30, 0.30)),
        min_object_separation_m=0.012, randomize_layout=False, seed=args.seed)
    backend = LearnedQBackend(args.checkpoint)
    experiment_dt_sec = float(env.model.opt.timestep) * env.frame_skip

    output = Path(args.output).expanduser().resolve()
    rows = []
    previous_usage = None
    if args.resume and output.exists():
        previous = json.load(open(output, encoding="utf-8"))
        rows = list(previous.get("episodes", []))
        previous_usage = previous.get("api_usage_cumulative")
    completed = {
        (row["algorithm"], row["condition"], row["target_index"], row["repetition"])
        for row in rows
    }

    def cumulative_usage():
        if not previous_usage:
            return dict(args.api_usage)
        return {
            key: int(previous_usage.get(key, 0)) + int(args.api_usage.get(key, 0))
            for key in args.api_usage
        }

    def report():
        return {
            "schema_version": 1,
            "design": "image-only VLM joystick; paired layouts and SA algorithms",
            "hypothesis": (
                "Workspace optimization improves intent accuracy and efficiency "
                "when joystick actions are generated from pixels by a VLM."),
            "visual_input_contract": {
                "model_receives": ["labeled operator-view PNG", "target name", "phase"],
                "model_does_not_receive": [
                    "target coordinates", "gripper coordinates", "relative displacement",
                    "distance", "simulator state arrays"],
                "cache_key": "SHA-256 of PNG pixels, target name, phase, and model",
            },
            "wrong_commit_protocol": (
                "terminate immediately and assign the 30 s failure cap in analysis"
                if args.terminate_on_wrong_commit else "continue simulation"),
            "model": args.model,
            "image_detail": args.image_detail,
            "vlm_intent_min_hold_sec": args.vlm_intent_min_hold_sec,
            "vlm_fine_min_hold_sec": args.vlm_fine_min_hold_sec,
            "fine_adjustment_timeout_sec": args.fine_adjustment_timeout_sec,
            "noise_profile": args.noise_profile,
            "dt_sec": experiment_dt_sec,
            "seed_base": args.seed,
            "repetitions": args.repetitions,
            "target_indices": targets,
            "algorithms": algorithms,
            "layouts": layout_sources,
            "planned_episodes": len(layouts) * len(algorithms) * len(targets) * args.repetitions,
            "completed_episodes": len(rows),
            "api_usage_this_process": args.api_usage,
            "api_usage_cumulative": cumulative_usage(),
            "decision_cache_entries": len(args.decision_cache),
            "summary": summarize(rows, list(layouts)),
            "episodes": rows,
        }

    def checkpoint():
        save_json_atomic(output, report())
        save_json_atomic(cache_path, {
            "schema_version": 1,
            "policy_version": "vlm_image_v3_reaction_hold_correction_noise_no_coordinates",
            "model": args.model,
            "decisions": args.decision_cache,
        })

    try:
        for repetition in range(args.repetitions):
            for target_index in targets:
                episode_seed = args.seed + target_index * 1000 + repetition
                for algorithm in algorithms:
                    for condition, layout_xy in layouts.items():
                        key = (algorithm, condition, target_index, repetition)
                        if key in completed:
                            continue
                        row = run_episode(
                            env, backend, layout_xy, condition, algorithm,
                            target_index, repetition, episode_seed, args, names)
                        rows.append(row)
                        completed.add(key)
                        checkpoint()
                        print("[{}/{}] rep={} target={} {} {} success={} intent={} "
                              "time={:.2f} api_requests={}".format(
                                  len(rows), report()["planned_episodes"], repetition,
                                  IDS[target_index], algorithm, condition,
                                  row["task_success"], row["intent_correct"],
                                  row["completion_time_sec"],
                                  args.api_usage["requests"]), flush=True)
    finally:
        env.close()
        checkpoint()
    print(json.dumps({
        "output": str(output),
        "completed_episodes": len(rows),
        "api_usage_cumulative": cumulative_usage(),
        "summary": summarize(rows, list(layouts)),
    }, indent=2))


if __name__ == "__main__":
    main()
