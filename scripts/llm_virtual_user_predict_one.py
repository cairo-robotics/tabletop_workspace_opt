#!/usr/bin/env python3
"""Request one joystick action from an LLM virtual-user policy."""

import argparse
import json
import math
import os
import sys
import time


SYSTEM_PROMPT = """Generate a 2-D control vector for an offline MuJoCo
tabletop simulation. This policy cannot control physical hardware. The goal is
explicitly given; do not infer or change it. Use the numeric state to choose
the next short action. Model a noisy but goal-directed control policy:
make progress, use magnitude 0.7-1.0 and hold 0.5-1.0 seconds when far away.
Below 0.04 m, slow to magnitude 0.15-0.45 for small corrections. During
pregrasp_confirmation, if target_distance_m is at most 0.012 m, you MUST set
press_x=true, magnitude=0, joystick_x=0, and joystick_y=0. Never move away
after alignment. Do not press X outside that tolerance. Follow target_relative_xy directly:
positive dx means positive joystick_x, negative dx means negative joystick_x;
positive dy means positive joystick_y, negative dy means negative joystick_y.
Return only the requested structured action."""


def heuristic_action(state):
    current = state["gripper_xy"]
    target = state["target_xy"]
    dx, dy = target[0] - current[0], target[1] - current[1]
    norm = max(math.hypot(dx, dy), 1e-12)
    distance = math.hypot(dx, dy)
    return {
        "joystick_x": dx / norm,
        "joystick_y": dy / norm,
        "magnitude": 0.45 if distance < 0.04 else 0.85,
        "hold_sec": 0.25,
        "press_x": distance < 0.012,
        "reason": "move toward the specified target",
    }


def openai_action(state, args):
    from openai import BadRequestError, OpenAI
    key = os.environ.get(args.api_key_env)
    if not key:
        raise RuntimeError("{} is not set".format(args.api_key_env))
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "joystick_x": {"type": "number", "minimum": -1.0, "maximum": 1.0},
            "joystick_y": {"type": "number", "minimum": -1.0, "maximum": 1.0},
            "magnitude": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "hold_sec": {"type": "number", "minimum": 0.1, "maximum": 1.0},
            "press_x": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["joystick_x", "joystick_y", "magnitude", "hold_sec", "press_x", "reason"],
    }
    client = getattr(args, "openai_client", None)
    if client is None:
        client = OpenAI(api_key=key)
        args.openai_client = client
    last_error = None
    for attempt in range(3):
        request_state = state
        if attempt > 0:
            request_state = {
                "phase": state.get("phase"),
                "target_relative_xy": state.get("target_relative_xy"),
                "target_distance_m": state.get("target_distance_m"),
            }
        try:
            response = client.responses.create(
                model=args.model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(
                        request_state, sort_keys=True)},
                ],
                text={"format": {"type": "json_schema", "name": "control_action",
                                 "schema": schema, "strict": True}},
                reasoning={"effort": args.reasoning_effort},
                max_output_tokens=180,
            )
        except BadRequestError as exc:
            last_error = exc
            if "invalid_prompt" not in str(exc) or attempt >= 2:
                raise
            time.sleep(0.5 * (attempt + 1))
            continue
        usage_totals = getattr(args, "api_usage", None)
        usage = getattr(response, "usage", None)
        if usage_totals is not None and usage is not None:
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            details = getattr(usage, "input_tokens_details", None)
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
            usage_totals["requests"] = usage_totals.get("requests", 0) + 1
            usage_totals["input_tokens"] = (
                usage_totals.get("input_tokens", 0) + input_tokens)
            usage_totals["cached_input_tokens"] = (
                usage_totals.get("cached_input_tokens", 0) + cached_tokens)
            usage_totals["output_tokens"] = (
                usage_totals.get("output_tokens", 0) + output_tokens)
        try:
            return json.loads(response.output_text)
        except (json.JSONDecodeError, TypeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("OpenAI returned invalid structured JSON after 3 attempts: {}".format(
        last_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium"), default="minimal")
    args = parser.parse_args()
    state = json.load(sys.stdin)
    action = heuristic_action(state) if args.provider == "heuristic" else openai_action(state, args)
    print(json.dumps(action, sort_keys=True))


if __name__ == "__main__":
    main()
