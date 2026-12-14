#!/usr/bin/env python3
"""Run one closed-loop LLM joystick pilot on a saved tabletop layout."""

import argparse
import json
import math
import os

import numpy as np

from llm_virtual_user_predict_one import heuristic_action, openai_action


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--position-key", choices=("initial_positions", "optimized_positions"),
                        default="optimized_positions")
    parser.add_argument("--target-id", default="32")
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    parser.add_argument("--max-decisions", type=int, default=20)
    parser.add_argument("--max-speed-mps", type=float, default=0.039)
    parser.add_argument("--confirm-tolerance-m", type=float, default=0.012)
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_virtual_user_pilot.json"))
    args = parser.parse_args()
    with open(args.layout, encoding="utf-8") as handle:
        payload = json.load(handle)
    positions = payload[args.position_key]
    names = dict(zip([str(value) for value in payload["candidate_ids"]], payload["object_names"]))
    candidates = {str(key): value["xy"] for key, value in positions.items()}
    if args.target_id not in candidates:
        raise RuntimeError("target {} not in layout".format(args.target_id))
    current = np.asarray(payload.get("start_xy") or payload["plate_xy"], dtype=float)
    target = np.asarray(candidates[args.target_id], dtype=float)
    history = []
    confirmed = False
    for decision in range(args.max_decisions):
        distance = float(np.linalg.norm(target - current))
        state = {
            "decision_index": decision,
            "target_id": args.target_id,
            "target_name": names.get(args.target_id, args.target_id),
            "gripper_xy": current.tolist(),
            "target_xy": target.tolist(),
            "target_distance_m": distance,
            "candidates": candidates,
            "recent_actions": history[-4:],
        }
        action = heuristic_action(state) if args.provider == "heuristic" else openai_action(state, args)
        direction = np.asarray([action["joystick_x"], action["joystick_y"]], dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            direction /= norm
        displacement = (direction * float(action["magnitude"]) * args.max_speed_mps
                        * float(action["hold_sec"]))
        before = current.copy()
        current += displacement
        after_distance = float(np.linalg.norm(target - current))
        row = {
            "decision": decision, "before_xy": before.tolist(), "action": action,
            "displacement_xy": displacement.tolist(), "after_xy": current.tolist(),
            "distance_before_m": distance, "distance_after_m": after_distance,
        }
        history.append(row)
        print("decision={} distance={:.3f}->{:.3f} action=({:+.2f},{:+.2f}) mag={:.2f} hold={:.2f} x={}".format(
            decision, distance, after_distance, action["joystick_x"], action["joystick_y"],
            action["magnitude"], action["hold_sec"], action["press_x"]), flush=True)
        if action["press_x"] and after_distance <= args.confirm_tolerance_m:
            confirmed = True
            break
    report = {
        "layout": os.path.abspath(args.layout), "position_key": args.position_key,
        "target_id": args.target_id, "provider": args.provider, "model": args.model,
        "confirmed": confirmed, "decisions": len(history),
        "final_distance_m": float(np.linalg.norm(target - current)), "history": history,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({key: report[key] for key in (
        "provider", "model", "confirmed", "decisions", "final_distance_m")}, indent=2))


if __name__ == "__main__":
    main()
