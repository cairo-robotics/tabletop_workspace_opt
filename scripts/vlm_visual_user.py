#!/usr/bin/env python3
"""Image-only VLM joystick policy for the MuJoCo workspace experiment."""

import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_llm_sa_closed_loop_pilot import LLMJoystickUser


SYSTEM_PROMPT = """You are a virtual human operating a 2-D joystick in an
offline tabletop robot simulation. You receive an operator-view image. The
requested target is named in the image and text. Determine the joystick action
only from visible pixels; never assume hidden coordinates. In the image, +X is
right and +Y is up. Move the red GRIPPER cross toward the center of the named
target. When far away, use magnitude 0.7-1.0 and hold 0.5-1.0 seconds. Near the
target, use magnitude 0.15-0.45 and hold 0.1-0.35 seconds. In
fine-adjustment phases, use the ALIGNMENT ZOOM inset: the target center is the
black bullseye and the gripper is the red cross. Make only a small correction
toward the bullseye. In
pregrasp_confirmation, press X only when the gripper cross appears centered on
the target. Return only the requested structured action."""


COLORS = {
    "bread_bottom": (83, 154, 204),
    "beef_patty": (242, 142, 43),
    "tomato": (87, 176, 90),
    "onion": (225, 87, 89),
    "cheese": (177, 143, 206),
    "bread_top": (176, 122, 105),
    "lettuce": (232, 142, 194),
}


def _font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_operator_view(env, names, target_name, phase, size=640):
    """Render a labeled pixel observation without exposing numeric positions."""
    image = Image.new("RGB", (size, size), (244, 247, 249))
    draw = ImageDraw.Draw(image)
    title_font = _font(25, bold=True)
    label_font = _font(15, bold=True)
    small_font = _font(14)
    left, right = 64, size - 38
    top, bottom = 76, size - 62
    x_min, x_max = 0.22, 0.86
    y_min, y_max = -0.34, 0.42

    def pixel(xy):
        px = left + (float(xy[0]) - x_min) / (x_max - x_min) * (right - left)
        py = bottom - (float(xy[1]) - y_min) / (y_max - y_min) * (bottom - top)
        return int(round(px)), int(round(py))

    draw.text((left, 18), "Target: {}".format(target_name), fill=(18, 44, 64), font=title_font)
    draw.text((right - 185, 24), "phase: {}".format(phase), fill=(72, 88, 99), font=small_font)
    draw.rounded_rectangle((left, top, right, bottom), radius=8,
                           fill=(228, 214, 194), outline=(55, 66, 72), width=3)
    plate = pixel(env.body_position("plate")[:2])
    plate_radius = 39
    draw.ellipse((plate[0] - plate_radius, plate[1] - plate_radius,
                  plate[0] + plate_radius, plate[1] + plate_radius),
                 fill=(215, 226, 233), outline=(80, 96, 106), width=2)
    draw.text((plate[0] - 20, plate[1] - 8), "plate", fill=(70, 82, 90), font=small_font)

    radii = getattr(env, "object_radii", np.full(len(names), 0.035))
    for index, name in enumerate(names):
        center = pixel(env.body_position(name)[:2])
        radius = max(25, int(float(radii[index]) / (x_max - x_min) * (right - left)))
        color = COLORS.get(name, (160, 170, 180))
        if name == "cheese":
            draw.rounded_rectangle((center[0] - radius, center[1] - radius,
                                    center[0] + radius, center[1] + radius),
                                   radius=3, fill=color, outline=(45, 50, 54), width=3)
        else:
            draw.ellipse((center[0] - radius, center[1] - radius,
                          center[0] + radius, center[1] + radius),
                         fill=color, outline=(45, 50, 54), width=3)
        box = draw.textbbox((0, 0), name, font=label_font)
        text_width = box[2] - box[0]
        draw.rectangle((center[0] - text_width // 2 - 3, center[1] - 9,
                        center[0] + text_width // 2 + 3, center[1] + 10),
                       fill=(255, 255, 255))
        draw.text((center[0] - text_width // 2, center[1] - 9), name,
                  fill=(20, 24, 28), font=label_font)

    gripper = pixel(env._ee_position()[:2])
    cross = 17
    draw.line((gripper[0] - cross, gripper[1], gripper[0] + cross, gripper[1]),
              fill=(220, 25, 35), width=6)
    draw.line((gripper[0], gripper[1] - cross, gripper[0], gripper[1] + cross),
              fill=(220, 25, 35), width=6)
    draw.ellipse((gripper[0] - 7, gripper[1] - 7, gripper[0] + 7, gripper[1] + 7),
                 outline=(255, 255, 255), width=2)
    draw.text((gripper[0] + 20, gripper[1] - 10), "GRIPPER", fill=(180, 0, 12), font=label_font)

    if phase in ("pregrasp_adjustment", "pregrasp_confirmation"):
        # A visual-only magnified alignment view.  Six millimetres corresponds
        # to roughly 14 pixels here instead of about five in the full view.
        target_xy = env.body_position(target_name)[:2]
        gripper_xy = env._ee_position()[:2]
        inset_size = 220
        inset_left, inset_top = right - inset_size - 12, top + 12
        inset_right, inset_bottom = inset_left + inset_size, inset_top + inset_size
        draw.rectangle((inset_left, inset_top, inset_right, inset_bottom),
                       fill=(250, 252, 253), outline=(12, 32, 46), width=4)
        draw.rectangle((inset_left, inset_top, inset_right, inset_top + 30),
                       fill=(12, 45, 67))
        draw.text((inset_left + 9, inset_top + 5), "ALIGNMENT ZOOM",
                  fill=(255, 255, 255), font=label_font)
        center = np.asarray([(inset_left + inset_right) / 2.0,
                             (inset_top + inset_bottom + 30) / 2.0])
        pixels_per_m = 1550.0
        delta = np.asarray(gripper_xy, dtype=float) - np.asarray(target_xy, dtype=float)
        gripper_zoom = center + np.asarray([delta[0], -delta[1]]) * pixels_per_m
        gripper_zoom = np.clip(
            gripper_zoom,
            [inset_left + 12, inset_top + 42],
            [inset_right - 12, inset_bottom - 12])
        draw.ellipse((int(center[0] - 34), int(center[1] - 34),
                      int(center[0] + 34), int(center[1] + 34)),
                     outline=(65, 80, 88), width=3)
        draw.ellipse((int(center[0] - 6), int(center[1] - 6),
                      int(center[0] + 6), int(center[1] + 6)),
                     fill=(15, 20, 24))
        gx, gy = int(gripper_zoom[0]), int(gripper_zoom[1])
        draw.line((gx - 14, gy, gx + 14, gy), fill=(220, 25, 35), width=5)
        draw.line((gx, gy - 14, gx, gy + 14), fill=(220, 25, 35), width=5)

    origin = (left + 24, bottom - 24)
    draw.line((origin[0], origin[1], origin[0] + 58, origin[1]), fill=(20, 30, 35), width=3)
    draw.line((origin[0], origin[1], origin[0], origin[1] - 58), fill=(20, 30, 35), width=3)
    draw.polygon([(origin[0] + 58, origin[1]), (origin[0] + 48, origin[1] - 5),
                  (origin[0] + 48, origin[1] + 5)], fill=(20, 30, 35))
    draw.polygon([(origin[0], origin[1] - 58), (origin[0] - 5, origin[1] - 48),
                  (origin[0] + 5, origin[1] - 48)], fill=(20, 30, 35))
    draw.text((origin[0] + 61, origin[1] - 9), "+X", fill=(20, 30, 35), font=label_font)
    draw.text((origin[0] - 13, origin[1] - 78), "+Y", fill=(20, 30, 35), font=label_font)
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def openai_visual_action(image_png, target_name, phase, args):
    from openai import BadRequestError, OpenAI
    key = os.environ.get(args.api_key_env)
    if not key:
        raise RuntimeError("{} is not set".format(args.api_key_env))
    usage_totals = getattr(args, "api_usage", None)
    request_limit = int(getattr(args, "max_api_requests", 0) or 0)
    if (request_limit > 0 and usage_totals is not None
            and int(usage_totals.get("requests", 0)) >= request_limit):
        raise RuntimeError("OpenAI request limit reached: {}".format(request_limit))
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
    encoded = base64.b64encode(image_png).decode("ascii")
    prompt = ("Requested target: {}. Current phase: {}. Choose the next joystick "
              "action using only the image.".format(target_name, phase))
    last_error = None
    for attempt in range(3):
        try:
            response = client.responses.create(
                model=args.model,
                input=[{"role": "system", "content": SYSTEM_PROMPT}, {
                    "role": "user", "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": "data:image/png;base64," + encoded,
                         "detail": getattr(args, "image_detail", "low")},
                    ]}],
                text={"format": {"type": "json_schema", "name": "visual_control_action",
                                  "schema": schema, "strict": True}},
                reasoning={"effort": args.reasoning_effort},
                max_output_tokens=180,
            )
        except BadRequestError as exc:
            last_error = exc
            if attempt >= 2:
                raise
            time.sleep(0.5 * (attempt + 1))
            continue
        usage = getattr(response, "usage", None)
        if usage_totals is not None and usage is not None:
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            details = getattr(usage, "input_tokens_details", None)
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
            usage_totals["requests"] = usage_totals.get("requests", 0) + 1
            usage_totals["input_tokens"] = usage_totals.get("input_tokens", 0) + input_tokens
            usage_totals["cached_input_tokens"] = usage_totals.get("cached_input_tokens", 0) + cached_tokens
            usage_totals["output_tokens"] = usage_totals.get("output_tokens", 0) + output_tokens
        return json.loads(response.output_text)
    raise RuntimeError("OpenAI visual action failed: {}".format(last_error))


class VLMJoystickUser(LLMJoystickUser):
    """LLMJoystickUser whose policy input is an operator-view PNG only."""

    def __init__(self, args, config, target_id, target_name, visual_observer, seed=0):
        super().__init__("openai_vision", args, config, target_id, target_name, seed=seed)
        self.visual_observer = visual_observer

    def _decide(self, state, target, phase):
        image_png = self.visual_observer(self.target_name, phase)
        digest = hashlib.sha256(
            image_png + self.target_name.encode("utf-8") + phase.encode("utf-8")
            + str(getattr(self.args, "model", "")).encode("utf-8")
            + b"vlm_image_v3_reaction_hold_correction_noise").hexdigest()
        cache_key = "vlm_image_v3:" + digest
        decision_cache = getattr(self.args, "decision_cache", None)
        cache_hit = decision_cache is not None and cache_key in decision_cache
        if cache_hit:
            action = dict(decision_cache[cache_key])
        else:
            action = openai_visual_action(
                image_png, self.target_name, phase, self.args)
            if decision_cache is not None:
                decision_cache[cache_key] = dict(action)
            frame_dir = getattr(self.args, "visual_frame_dir", None)
            limit = int(getattr(self.args, "visual_frame_limit", 0))
            saved = int(getattr(self.args, "visual_frames_saved", 0))
            if frame_dir and saved < limit:
                path = Path(frame_dir)
                path.mkdir(parents=True, exist_ok=True)
                (path / "frame_{:04d}_{}_{}.png".format(
                    saved, self.target_id, phase)).write_bytes(image_png)
                self.args.visual_frames_saved = saved + 1
        action = dict(action)
        distance = float(np.linalg.norm(
            np.asarray(target, dtype=float) - np.asarray(state, dtype=float)))
        protocol_override = False
        if phase == "pregrasp_confirmation" and distance <= 0.012:
            # The experiment protocol specifies that grasp is automatic after
            # X once the pregrasp is aligned.  This guard mirrors the original
            # virtual-user implementation and prevents an already aligned user
            # from moving away because of pixel-level confirmation ambiguity.
            protocol_override = not bool(action.get("press_x", False))
            action.update({
                "joystick_x": 0.0,
                "joystick_y": 0.0,
                "magnitude": 0.0,
                "press_x": True,
            })
        self.action = action
        minimum_hold = (
            float(getattr(self.args, "vlm_intent_min_hold_sec", 0.6))
            if phase == "intent_control" else
            float(getattr(self.args, "vlm_fine_min_hold_sec", self.config.dt)))
        self.hold_remaining = max(
            self.config.dt, minimum_hold, float(action["hold_sec"]))
        self.confirm_requested = bool(action["press_x"])
        self.history.append({
            "decision": self.decision_index,
            "phase": phase,
            "action": action,
            "cache_hit": cache_hit,
            "cache_key": cache_key,
            "observation_mode": "labeled_operator_view_png_no_coordinates",
            "protocol_override": protocol_override,
        })
        self.decision_index += 1
