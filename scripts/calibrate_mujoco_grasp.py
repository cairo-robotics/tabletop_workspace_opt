#!/usr/bin/env python3
"""Grid-search MuJoCo sandwich grasp calibration in a single-object scene."""

import argparse
import csv
import itertools
import json
import os
import sys

import mujoco
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from learned_q.sawyer_goal_q_env import SawyerGoalQEnv
from validate_mujoco_sa_layouts import NAMES, hold_gripper, move_pose


BASE_QUAT_XYZW = np.asarray([2.0 ** -0.5, 2.0 ** -0.5, 0.0, 0.0])
TARGET_XY = np.asarray([0.68, 0.0])


def parse_values(text):
    return [float(value) for value in str(text).split(",") if value.strip()]


def multiply_quat_xyzw(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.asarray([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ])


def yawed_grasp_quat(yaw_deg):
    angle = np.deg2rad(float(yaw_deg)) * 0.5
    yaw = np.asarray([0.0, 0.0, np.sin(angle), np.cos(angle)])
    result = multiply_quat_xyzw(yaw, BASE_QUAT_XYZW)
    return result / np.linalg.norm(result)


def target_finger_contacts(env, target_name):
    target_geom = "manip_object_{}".format(target_name)
    fingers = set()
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        geom_ids = (contact.geom1, contact.geom2)
        names = {env.model.geom(geom_id).name or "" for geom_id in geom_ids}
        if target_geom not in names:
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


def hold_and_measure_contacts(env, opening, steps):
    arm = env._arm_qpos()
    fingers = set()
    for _ in range(steps):
        env.data.ctrl[:7] = arm + env.data.qfrc_bias[env.arm_dof_addresses] / env.actuator_gains
        env.data.ctrl[7:9] = opening
        mujoco.mj_step(env.model, env.data)
        fingers.update(target_finger_contacts(env, env.object_names[env.goal_index]))
    return fingers


def prepare_single_object(env, target_name, object_friction):
    target_index = env.object_names.index(target_name)
    env.goal_index = target_index
    for index, name in enumerate(env.object_names):
        body_id = env.object_body_ids[index]
        geom_start = int(env.model.body_geomadr[body_id])
        geom_count = int(env.model.body_geomnum[body_id])
        for geom_id in range(geom_start, geom_start + geom_count):
            if name == target_name:
                env.model.geom_contype[geom_id] = 1
                env.model.geom_conaffinity[geom_id] = 1
                env.model.geom_friction[geom_id, 0] = object_friction
            else:
                env.model.geom_contype[geom_id] = 0
                env.model.geom_conaffinity[geom_id] = 0
        if name == target_name:
            address = env.object_qpos_addresses[index]
            env.data.qpos[address:address + 2] = TARGET_XY
            env.data.qvel[env.object_dof_addresses[index]:env.object_dof_addresses[index] + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(300):
        env.data.ctrl[:7] = env.nominal_arm_qpos
        mujoco.mj_step(env.model, env.data)


def run_trial(scene, target_name, height_m, x_offset_m, yaw_deg, friction, seed):
    env = SawyerGoalQEnv(
        scene_xml=scene, object_names=NAMES, randomize_layout=False,
        seed=seed, frame_skip=80,
    )
    try:
        env.reset(seed=seed, options={"goal_index": NAMES.index(target_name)})
        prepare_single_object(env, target_name, friction)
        initial = env.body_position(target_name).copy()
        quat = yawed_grasp_quat(yaw_deg)
        grasp = initial.copy()
        grasp[:2] += [x_offset_m, 0.0]
        grasp[2] += height_m
        pregrasp = grasp.copy()
        pregrasp[2] += 0.080
        reached, _, _, _ = move_pose(env, pregrasp, quat, max_steps=70, tolerance=0.015)
        hold_gripper(env, 0.035, steps=180)
        descended, _, _, _ = move_pose(
            env, grasp, quat, max_steps=35, tolerance=0.010, gripper=0.035)
        before_close = env.body_position(target_name).copy()
        fingers = hold_and_measure_contacts(env, 0.0, steps=450)
        after_close = env.body_position(target_name).copy()
        hand_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "right_l6")
        lift = env.data.xpos[hand_id].copy()
        lift[2] += 0.10
        lift_done, _, _, _ = move_pose(
            env, lift, quat, max_steps=35, tolerance=0.015, gripper=0.0)
        final = env.body_position(target_name).copy()
        push = float(np.linalg.norm(after_close[:2] - before_close[:2]))
        lift_delta = float(final[2] - after_close[2])
        success = bool(reached and descended and lift_done and lift_delta >= 0.04)
        score = (100.0 if success else 0.0) + 20.0 * lift_delta - 8.0 * push
        return {
            "target": target_name, "height_m": height_m, "x_offset_m": x_offset_m,
            "yaw_deg": yaw_deg, "friction": friction,
            "pregrasp_reached": bool(reached), "grasp_reached": bool(descended),
            "lift_motion_completed": bool(lift_done),
            "finger_contacts": sorted(fingers), "two_finger_contact": len(fingers) == 2,
            "object_xy_push_m": push, "object_lift_delta_m": lift_delta,
            "success": success, "score": score,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=os.path.join(
        PROJECT_ROOT, "src", "assets", "scene_sandwich_dynamic.xml"))
    parser.add_argument("--targets", default="bread_top,tomato")
    parser.add_argument("--heights-mm", default="110,120,130,140,150")
    parser.add_argument("--x-offsets-mm", default="-20,-10,0,10,20")
    parser.add_argument("--yaw-deg", default="-20,0,20")
    parser.add_argument("--frictions", default="1,3")
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "mujoco_grasp_calibration.json"))
    args = parser.parse_args()
    targets = [value.strip() for value in args.targets.split(",") if value.strip()]
    grid = list(itertools.product(
        targets, parse_values(args.heights_mm), parse_values(args.x_offsets_mm),
        parse_values(args.yaw_deg), parse_values(args.frictions)))
    rows = []
    for index, (target, height_mm, x_mm, yaw, friction) in enumerate(grid):
        print("[{}/{}] {} h={} x={} yaw={} mu={}".format(
            index + 1, len(grid), target, height_mm, x_mm, yaw, friction), flush=True)
        rows.append(run_trial(
            args.scene, target, height_mm / 1000.0, x_mm / 1000.0,
            yaw, friction, args.seed + index))
    ranked = sorted(rows, key=lambda row: row["score"], reverse=True)
    report = {
        "scene": os.path.abspath(args.scene), "trials": len(rows),
        "successes": sum(row["success"] for row in rows),
        "two_finger_contacts": sum(row["two_finger_contact"] for row in rows),
        "best_by_target": {
            target: next((row for row in ranked if row["target"] == target), None)
            for target in targets
        },
        "results": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    csv_path = os.path.splitext(args.output)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "finger_contacts": "|".join(row["finger_contacts"])})
    print(json.dumps({
        "trials": len(rows), "successes": report["successes"],
        "two_finger_contacts": report["two_finger_contacts"],
        "best_by_target": report["best_by_target"],
        "output": os.path.abspath(args.output), "csv": os.path.abspath(csv_path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
