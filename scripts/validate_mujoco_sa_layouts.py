#!/usr/bin/env python3
"""Headless MuJoCo validation of baseline and optimized sandwich layouts.

This validates physical placement, Sawyer hover reachability, non-target
contacts, and a simple descend/close/lift grasp. A failed lift is reported; it
is not replaced by a geometric success proxy.
"""

import argparse
import json
import os
import sys

import mujoco
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from learned_q.sawyer_goal_q_env import SawyerGoalQEnv
from shared_autonomy.headless_virtual_user_sim import legacy_layout_to_headless


NAMES = ("bread_bottom", "beef_patty", "tomato", "onion", "cheese", "bread_top", "lettuce")

# Match launch/user_study.launch and sam_sandwich_grasp_node.py.  The grasp
# pose is expressed at right_hand, not at the fingertip: local +Z points down,
# local +Y points along world +X, and the 130 mm offset accounts for the hand
# to finger-tip distance.  RelaxedIK expects quaternions in xyzw order.
REAL_GRASP_QUAT_XYZW = np.asarray([2.0 ** -0.5, 2.0 ** -0.5, 0.0, 0.0])
REAL_GRASP_HEIGHT_M = 0.130
REAL_PREGRASP_OFFSET_M = 0.080
REAL_GRASP_XY_OFFSET_M = np.asarray([0.020, 0.0])


def set_layout(env, layout):
    by_name = {item["name"]: item for item in layout["objects"]}
    for index, name in enumerate(env.object_names):
        item = by_name[name]
        address = env.object_qpos_addresses[index]
        env.data.qpos[address:address + 2] = item["pose"][:2]
        env.data.qvel[env.object_dof_addresses[index]:env.object_dof_addresses[index] + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(400):
        env.data.ctrl[:7] = env.nominal_arm_qpos
        mujoco.mj_step(env.model, env.data)


def object_robot_contacts(env):
    contacts = set()
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        first = env.model.geom(contact.geom1).name or "robot_or_unnamed"
        second = env.model.geom(contact.geom2).name or "robot_or_unnamed"
        if first.startswith("manip_object_") and second != "tabletop":
            contacts.add(first.replace("manip_object_", ""))
        if second.startswith("manip_object_") and first != "tabletop":
            contacts.add(second.replace("manip_object_", ""))
    return contacts


def move_cartesian(env, target, max_steps=60, tolerance=0.02, gripper=0.0):
    touched = set()
    valid = True
    for step in range(max_steps):
        delta = np.asarray(target) - env._ee_position()
        if np.linalg.norm(delta) <= tolerance:
            return True, valid, step, touched
        action = unit(delta) * min(float(np.linalg.norm(delta)), env.max_action_m)
        env.data.ctrl[7:9] = gripper
        valid = env._solve_cartesian_action(action)
        touched.update(object_robot_contacts(env))
        if not valid:
            return False, False, step + 1, touched
    return False, valid, max_steps, touched


def move_pose(env, target, orientation_xyzw, max_steps=80, tolerance=0.015,
              gripper=0.0):
    """Track the real executor's absolute right_hand pose with MuJoCo IK."""
    touched = set()
    valid = True
    target = np.asarray(target, dtype=float)
    orientation_xyzw = np.asarray(orientation_xyzw, dtype=float)
    # RelaxedIK/ROS calls this frame right_hand; the MuJoCo XML calls the
    # equivalent terminal arm body right_l6 (attachment_site is fixed to it).
    hand_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "right_l6")
    hand_position = lambda: env.data.xpos[hand_body_id].copy()
    desired_wxyz = orientation_xyzw[[3, 0, 1, 2]]
    desired_rotation = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(desired_rotation, desired_wxyz)
    desired_rotation = desired_rotation.reshape(3, 3)
    for step in range(max_steps):
        distance = float(np.linalg.norm(target - hand_position()))
        current_rotation = env.data.xmat[hand_body_id].reshape(3, 3).copy()
        rotation_error = 0.5 * sum(
            np.cross(current_rotation[:, axis], desired_rotation[:, axis])
            for axis in range(3)
        )
        if distance <= tolerance and np.linalg.norm(rotation_error) <= 0.08 and step > 0:
            return True, valid, step, touched
        try:
            jac_pos = np.zeros((3, env.model.nv), dtype=float)
            jac_rot = np.zeros((3, env.model.nv), dtype=float)
            mujoco.mj_jacBody(env.model, env.data, jac_pos, jac_rot, hand_body_id)
            jacobian = np.vstack((jac_pos[:, env.arm_dof_addresses],
                                  jac_rot[:, env.arm_dof_addresses]))
            error = np.concatenate((target - hand_position(), 0.65 * rotation_error))
            damping = 1e-3
            delta_q = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping * np.eye(6), error)
            max_joint_step = float(np.max(np.abs(delta_q)))
            if max_joint_step > 0.10:
                delta_q *= 0.10 / max_joint_step
            joint_target = env._arm_qpos() + delta_q
            joint_ranges = env.model.jnt_range[env.arm_joint_ids]
            joint_target = np.clip(joint_target, joint_ranges[:, 0], joint_ranges[:, 1])
            for _ in range(env.frame_skip):
                mujoco.mj_forward(env.model, env.data)
                gravity = env.data.qfrc_bias[env.arm_dof_addresses] / env.actuator_gains
                env.data.ctrl[:7] = joint_target + gravity
                env.data.ctrl[7:9] = gripper
                mujoco.mj_step(env.model, env.data)
            valid = bool(np.all(np.isfinite(env._arm_qpos())))
            touched.update(object_robot_contacts(env))
        except Exception:
            valid = False
        touched.update(object_robot_contacts(env))
        if not valid:
            return False, False, step + 1, touched
    return bool(np.linalg.norm(target - hand_position()) <= tolerance), valid, max_steps, touched


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def hold_gripper(env, opening, steps=600):
    arm = env._arm_qpos()
    for _ in range(steps):
        env.data.ctrl[:7] = arm + env.data.qfrc_bias[env.arm_dof_addresses] / env.actuator_gains
        env.data.ctrl[7:9] = opening
        mujoco.mj_step(env.model, env.data)


def validate_goal(scene, layout, target_name, seed):
    env = SawyerGoalQEnv(
        scene_xml=scene, object_names=NAMES, randomize_layout=False,
        seed=seed, frame_skip=120,
    )
    try:
        env.reset(seed=seed)
        set_layout(env, layout)
        settled = {name: env.body_position(name).copy() for name in NAMES}
        requested = {item["name"]: np.asarray(item["pose"][:2], dtype=float) for item in layout["objects"]}
        placement_error = {
            name: float(np.linalg.norm(settled[name][:2] - requested[name])) for name in NAMES
        }
        target_initial = settled[target_name].copy()
        grasp_pose = target_initial.copy()
        grasp_pose[:2] += REAL_GRASP_XY_OFFSET_M
        grasp_pose[2] += REAL_GRASP_HEIGHT_M
        pregrasp_pose = grasp_pose.copy()
        pregrasp_pose[2] += REAL_PREGRASP_OFFSET_M
        reached, ik_valid, approach_steps, approach_contacts = move_pose(
            env, pregrasp_pose, REAL_GRASP_QUAT_XYZW,
            max_steps=80, tolerance=0.015, gripper=0.0,
        )
        if not reached:
            hand_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "right_l6")
            return {
                "target": target_name, "hover_reached": False, "ik_valid": ik_valid,
                "approach_steps": approach_steps,
                "requested_pregrasp_xyz": pregrasp_pose.tolist(),
                "final_right_hand_xyz": env.data.xpos[hand_body_id].tolist(),
                "pregrasp_position_error_m": float(np.linalg.norm(
                    pregrasp_pose - env.data.xpos[hand_body_id])),
                "non_target_contacts": sorted(approach_contacts - {target_name}),
                "max_settle_xy_error_m": max(placement_error.values()),
                "grasp_attempted": False, "lift_success": False,
            }

        hold_gripper(env, 0.035, steps=300)
        # Recompute only XY from the settled target, preserving the real
        # right_hand height convention used by the ROS grasp publisher.
        grasp_site = env.body_position(target_name).copy()
        grasp_site[:2] += REAL_GRASP_XY_OFFSET_M
        grasp_site[2] += REAL_GRASP_HEIGHT_M
        descended, descent_valid, descent_steps, descent_contacts = move_pose(
            env, grasp_site, REAL_GRASP_QUAT_XYZW,
            max_steps=40, tolerance=0.010, gripper=0.035,
        )
        before_close = env.body_position(target_name).copy()
        hold_gripper(env, 0.0, steps=700)
        after_close = env.body_position(target_name).copy()
        hand_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "right_l6")
        lift_target = env.data.xpos[hand_body_id].copy()
        lift_target[2] += 0.10
        lifted, lift_valid, lift_steps, lift_contacts = move_pose(
            env, lift_target, REAL_GRASP_QUAT_XYZW,
            max_steps=40, tolerance=0.015, gripper=0.0,
        )
        final = env.body_position(target_name).copy()
        lift_delta = float(final[2] - after_close[2])
        retention_xy = float(np.linalg.norm(final[:2] - env._ee_position()[:2]))
        all_contacts = approach_contacts | descent_contacts | lift_contacts
        return {
            "target": target_name,
            "hover_reached": bool(reached), "ik_valid": bool(ik_valid),
            "approach_steps": approach_steps,
            "non_target_contacts": sorted(all_contacts - {target_name}),
            "max_settle_xy_error_m": max(placement_error.values()),
            "grasp_attempted": True, "descent_reached": bool(descended),
            "descent_ik_valid": bool(descent_valid), "descent_steps": descent_steps,
            "object_xy_push_on_close_m": float(np.linalg.norm(after_close[:2] - before_close[:2])),
            "lift_motion_completed": bool(lifted and lift_valid), "lift_steps": lift_steps,
            "object_lift_delta_m": lift_delta, "final_object_to_ee_xy_m": retention_xy,
            "lift_success": bool(lift_delta >= 0.04 and retention_xy <= 0.06),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-json", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_practical_yishiuan_metric.json"))
    parser.add_argument("--scene", default=os.path.join(
        PROJECT_ROOT, "src", "assets", "scene_sandwich_dynamic.xml"))
    parser.add_argument("--targets", default=",".join(NAMES))
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "mujoco_layout_validation.json"))
    args = parser.parse_args()
    with open(args.layout_json, encoding="utf-8") as handle:
        payload = json.load(handle)
    layouts = {
        "baseline": legacy_layout_to_headless(payload, "initial_positions"),
        "optimized": legacy_layout_to_headless(payload, "optimized_positions"),
    }
    targets = [value.strip() for value in args.targets.split(",") if value.strip()]
    results = {name: [] for name in layouts}
    for layout_name, layout in layouts.items():
        for index, target in enumerate(targets):
            print("validating {} {}".format(layout_name, target), flush=True)
            results[layout_name].append(validate_goal(
                args.scene, layout, target, args.seed + index,
            ))
    summary = {}
    for layout_name, rows in results.items():
        summary[layout_name] = {
            "goals": len(rows),
            "hover_reach_rate": float(np.mean([row["hover_reached"] for row in rows])),
            "goals_with_non_target_contact": int(sum(bool(row["non_target_contacts"]) for row in rows)),
            "lift_success_rate": float(np.mean([row["lift_success"] for row in rows])),
            "mean_max_settle_xy_error_m": float(np.mean([row["max_settle_xy_error_m"] for row in rows])),
        }
    report = {"scene": os.path.abspath(args.scene), "layout_source": os.path.abspath(args.layout_json),
              "grasp_parameters": {
                  "orientation_xyzw": REAL_GRASP_QUAT_XYZW.tolist(),
                  "grasp_height_offset_m": REAL_GRASP_HEIGHT_M,
                  "pregrasp_offset_m": REAL_PREGRASP_OFFSET_M,
                  "grasp_xy_offset_m": REAL_GRASP_XY_OFFSET_M.tolist(),
                  "source": "user_study.launch + sam_sandwich_grasp_node.py",
              },
              "summary": summary, "per_goal": results}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps({"summary": summary, "output": os.path.abspath(args.output)}, indent=2))


if __name__ == "__main__":
    main()
