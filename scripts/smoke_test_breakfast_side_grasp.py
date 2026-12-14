#!/usr/bin/env python3
"""Smoke-test auto-generated radial side grasps in the 3+3 breakfast scene."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from learned_q.sawyer_goal_q_env import SawyerGoalQEnv
from validate_mujoco_sa_layouts import hold_gripper, move_pose


DEFAULT_SCENE = ROOT / "src" / "assets" / "scene_breakfast_3x3.xml"
DEFAULT_CONFIG = ROOT / "config" / "scenes" / "scene_breakfast_3x3.yaml"
DEFAULT_OUTPUT = ROOT / "results" / "breakfast_3x3" / "side_grasp_smoke.json"

# Central real-world milk side-grasp orientation from fixed_grasp_candidates.yaml.
# RelaxedIK/MuJoCo pose helpers use xyzw ordering.
BASE_SIDE_QUAT_XYZW = np.asarray(
    [0.720047197594324, 0.0069804335009788585,
     0.6932343950663911, 0.030155932776727238],
    dtype=float,
)
BASE_SIDE_QUAT_XYZW /= np.linalg.norm(BASE_SIDE_QUAT_XYZW)

TEMPLATE_GRASP = {
    # right_l6 is approximately 130 mm behind the finger contact region in
    # the MuJoCo gripper model (the same offset used by sandwich validation).
    "cereal": {"half_long_m": 0.086, "tcp_standoff_m": 0.130},
    "milk": {"half_long_m": 0.050, "tcp_standoff_m": 0.130},
}


def quat_multiply_xyzw(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.asarray([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ])


def yawed_side_quat(yaw_deg):
    half = 0.5 * np.deg2rad(float(yaw_deg))
    yaw = np.asarray([0.0, 0.0, np.sin(half), np.cos(half)])
    result = quat_multiply_xyzw(yaw, BASE_SIDE_QUAT_XYZW)
    return result / np.linalg.norm(result)


def generated_poses(candidate, center_xyz, approach_xy, pregrasp_clearance_m):
    xy = np.asarray(center_xyz[:2], dtype=float)
    approach = np.asarray(approach_xy, dtype=float)
    approach /= max(float(np.linalg.norm(approach)), 1e-12)
    settings = TEMPLATE_GRASP[candidate["template"]]
    grasp = np.asarray(center_xyz, dtype=float).copy()
    grasp[:2] -= approach * (
        settings["half_long_m"] + settings["tcp_standoff_m"]
    )
    pregrasp = grasp.copy()
    pregrasp[:2] -= approach * float(pregrasp_clearance_m)
    return approach, pregrasp, grasp


def finger_contacts(env, target_body_id):
    fingers = set()
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        geom_ids = (int(contact.geom1), int(contact.geom2))
        if target_body_id not in {
            int(env.model.geom_bodyid[geom_id]) for geom_id in geom_ids
        }:
            continue
        body_names = {
            env.model.body(int(env.model.geom_bodyid[geom_id])).name or ""
            for geom_id in geom_ids
        }
        if "gripper_finger_left" in body_names:
            fingers.add("left")
        if "gripper_finger_right" in body_names:
            fingers.add("right")
    return fingers


def hold_and_collect_contacts(env, target_body_id, opening, steps):
    arm = env._arm_qpos()
    contacts = set()
    for _ in range(int(steps)):
        env.data.ctrl[:7] = (
            arm
            + env.data.qfrc_bias[env.arm_dof_addresses] / env.actuator_gains
        )
        env.data.ctrl[7:9] = float(opening)
        mujoco.mj_step(env.model, env.data)
        contacts.update(finger_contacts(env, target_body_id))
    return contacts


def disable_target_collision(env, body_id):
    start = int(env.model.body_geomadr[body_id])
    count = int(env.model.body_geomnum[body_id])
    for geom_id in range(start, start + count):
        env.model.geom_contype[geom_id] = 0
        env.model.geom_conaffinity[geom_id] = 0


def run_target(scene, candidates, candidate, approach_xy, args, seed):
    names = tuple(item["name"] for item in candidates)
    env = SawyerGoalQEnv(
        scene_xml=scene,
        object_names=names,
        randomize_layout=False,
        seed=seed,
        frame_skip=args.frame_skip,
        max_action_m=0.025,
    )
    try:
        target_index = names.index(candidate["name"])
        env.reset(seed=seed, options={"goal_index": target_index})
        target_body_id = env.object_body_ids[target_index]
        center = env.body_position(candidate["name"])
        approach, pregrasp, grasp = generated_poses(
            candidate, center, approach_xy, args.pregrasp_clearance_m
        )
        center_angle_deg = math.degrees(math.atan2(center[1], center[0]))
        orientation_yaw_deg = (
            args.orientation_yaw_scale
            * -max(args.min_wrist_yaw_deg, abs(center_angle_deg))
        )
        quat = yawed_side_quat(orientation_yaw_deg)

        hold_gripper(env, args.opening_m, steps=120)
        pre_reached, pre_valid, pre_steps, pre_contacts = move_pose(
            env, pregrasp, quat, max_steps=args.pregrasp_steps,
            tolerance=args.position_tolerance_m, gripper=args.opening_m,
        )
        grasp_reached = grasp_valid = False
        grasp_steps = 0
        grasp_contacts = set()
        closing_contacts = set()
        if pre_reached and pre_valid:
            grasp_reached, grasp_valid, grasp_steps, grasp_contacts = move_pose(
                env, grasp, quat, max_steps=args.grasp_steps,
                tolerance=args.position_tolerance_m, gripper=args.opening_m,
            )
        hand_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "right_l6"
        )
        hand_at_grasp = env.data.xpos[hand_id].copy()
        hand_position_error_m = float(np.linalg.norm(hand_at_grasp - grasp))
        hand_pregrasp_error_m = float(np.linalg.norm(hand_at_grasp - pregrasp))
        if grasp_reached and grasp_valid:
            closing_contacts = hold_and_collect_contacts(
                env, target_body_id, 0.0, args.close_steps
            )

        # Once X-triggered grasp reaches the recorded side pose, represent the
        # closed grasp as a kinematic attachment. This is intentional: the
        # scene's candidates are mocap bodies and paper-box friction is not the
        # experimental variable.
        attached = bool(grasp_reached and grasp_valid)
        lift_reached = False
        if attached:
            disable_target_collision(env, target_body_id)
            mocap_id = int(env.model.body_mocapid[target_body_id])
            object_hand_offset = env.data.mocap_pos[mocap_id] - hand_at_grasp
            lift_reached = True
            for step in range(1, args.lift_increments + 1):
                lift_target = hand_at_grasp.copy()
                lift_target[2] += args.lift_m * step / args.lift_increments
                reached, valid, _, _ = move_pose(
                    env, lift_target, quat, max_steps=args.lift_step_limit,
                    tolerance=args.position_tolerance_m, gripper=0.0,
                )
                current_hand = env.data.xpos[hand_id].copy()
                env.data.mocap_pos[mocap_id] = current_hand + object_hand_offset
                mujoco.mj_forward(env.model, env.data)
                if not (reached and valid):
                    lift_reached = False
                    break

        final = env.body_position(candidate["name"])
        lift_delta = float(final[2] - center[2])
        return {
            "target": candidate["name"],
            "group": candidate["group"],
            "template": candidate["template"],
            "center_xyz": center.tolist(),
            "approach_xy": approach.tolist(),
            "yaw_deg": float(candidate.get("yaw_deg", 0.0)),
            "orientation_yaw_scale": float(args.orientation_yaw_scale),
            "orientation_yaw_deg": float(orientation_yaw_deg),
            "pregrasp_xyz": pregrasp.tolist(),
            "grasp_xyz": grasp.tolist(),
            "pregrasp_reached": bool(pre_reached),
            "pregrasp_ik_valid": bool(pre_valid),
            "pregrasp_steps": int(pre_steps),
            "grasp_reached": bool(grasp_reached),
            "grasp_ik_valid": bool(grasp_valid),
            "grasp_steps": int(grasp_steps),
            "final_hand_xyz": hand_at_grasp.tolist(),
            "hand_to_pregrasp_position_error_m": hand_pregrasp_error_m,
            "hand_to_grasp_position_error_m": hand_position_error_m,
            "finger_contacts": sorted(closing_contacts),
            "two_finger_contact": len(closing_contacts) == 2,
            "non_target_contacts": sorted(
                (pre_contacts | grasp_contacts) - {candidate["name"]}
            ),
            "attached": attached,
            "lift_reached": bool(lift_reached),
            "object_lift_delta_m": lift_delta,
            "success": bool(
                pre_reached and pre_valid and grasp_reached and grasp_valid
                and attached and lift_reached
                and lift_delta >= 0.8 * args.lift_m
            ),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--targets", default="all")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--pregrasp-clearance-m", type=float, default=0.08)
    parser.add_argument("--opening-m", type=float, default=0.035)
    parser.add_argument("--lift-m", type=float, default=0.10)
    parser.add_argument("--frame-skip", type=int, default=80)
    parser.add_argument("--pregrasp-steps", type=int, default=220)
    parser.add_argument("--grasp-steps", type=int, default=120)
    parser.add_argument("--close-steps", type=int, default=300)
    parser.add_argument("--lift-increments", type=int, default=5)
    parser.add_argument("--lift-step-limit", type=int, default=16)
    parser.add_argument("--position-tolerance-m", type=float, default=0.025)
    parser.add_argument("--orientation-yaw-scale", type=float, default=1.0)
    parser.add_argument("--min-wrist-yaw-deg", type=float, default=20.0)
    args = parser.parse_args()

    scene = yaml.safe_load(args.config.read_text())["scene"]
    candidates = scene["candidates"]
    requested = (
        {item["name"] for item in candidates}
        if args.targets.strip().lower() == "all"
        else {value.strip() for value in args.targets.split(",") if value.strip()}
    )
    unknown = requested - {item["name"] for item in candidates}
    if unknown:
        raise ValueError("Unknown targets: {}".format(sorted(unknown)))

    rows = []
    for index, candidate in enumerate(candidates):
        if candidate["name"] not in requested:
            continue
        print("testing {}".format(candidate["name"]), flush=True)
        rows.append(run_target(
            args.scene.resolve(), candidates, candidate,
            scene.get("side_grasp_approach_xy", [1.0, 0.0]),
            args, args.seed + index,
        ))

    report = {
        "scene": str(args.scene.resolve()),
        "config": str(args.config.resolve()),
        "method": "ground-truth box pose -> fixed-axis short-face side grasp",
        "kinematic_attachment_after_grasp": True,
        "successes": sum(row["success"] for row in rows),
        "targets": len(rows),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({
        "output": str(args.output.resolve()),
        "successes": report["successes"],
        "targets": report["targets"],
    }, indent=2))


if __name__ == "__main__":
    main()
