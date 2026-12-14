"""Headless MuJoCo Sawyer environment for learning goal-conditioned Q costs."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


@contextmanager
def _working_directory(path):
    previous = os.getcwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(previous)


def _default_workspace_root():
    return Path(__file__).resolve().parents[2]


def _default_relaxed_ik_root():
    override = os.environ.get("RELAXED_IK_CORE_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return (_default_workspace_root().parent / "relaxed_ik_ros1" / "relaxed_ik_core").resolve()


class SawyerGoalQEnv(gym.Env):
    """Goal-conditioned Sawyer reaching with MuJoCo dynamics and RelaxedIK.

    The action is a Cartesian end-effector displacement in metres. RelaxedIK
    converts it to a joint-position target, then MuJoCo executes that target
    through the same position-servo model used by the ROS simulator.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scene_xml=None,
        object_names=("block1", "block2", "block3"),
        max_objects=8,
        max_episode_steps=80,
        frame_skip=120,
        max_action_m=0.025,
        goal_radius_m=0.055,
        goal_hover_m=0.10,
        dangerous_joint_delta_rad=0.15,
        randomize_layout=True,
        workspace_bounds=((0.52, 0.80), (-0.22, 0.22)),
        min_object_separation_m=0.025,
        seed=None,
    ):
        super().__init__()
        package_root = _default_workspace_root()
        self.scene_xml = Path(scene_xml or package_root / "src" / "assets" / "simple_scene.xml").resolve()
        if not self.scene_xml.exists():
            raise FileNotFoundError("MuJoCo scene not found: {}".format(self.scene_xml))

        self.object_names = tuple(str(name) for name in object_names)
        self.max_objects = int(max_objects)
        if not self.object_names:
            raise ValueError("object_names must contain at least one body")
        if len(self.object_names) > self.max_objects:
            raise ValueError("object count exceeds max_objects")

        self.max_episode_steps = int(max_episode_steps)
        self.frame_skip = int(frame_skip)
        self.max_action_m = float(max_action_m)
        self.goal_radius_m = float(goal_radius_m)
        self.goal_hover_m = float(goal_hover_m)
        self.dangerous_joint_delta_rad = float(dangerous_joint_delta_rad)
        self.randomize_layout = bool(randomize_layout)
        self.workspace_bounds = np.asarray(workspace_bounds, dtype=np.float64)
        self.min_object_separation_m = float(min_object_separation_m)

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        self.data = mujoco.MjData(self.model)
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector"
        )
        if self.ee_site_id < 0:
            raise ValueError("scene has no end_effector site")

        self.arm_joint_ids = np.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_j{}".format(i))
                for i in range(7)
            ],
            dtype=np.int32,
        )
        if np.any(self.arm_joint_ids < 0):
            raise ValueError("scene is missing one or more Sawyer arm joints")
        self.arm_qpos_addresses = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_dof_addresses = self.model.jnt_dofadr[self.arm_joint_ids]
        self.nominal_arm_qpos = np.asarray(
            [0.0, -1.1775, 0.0, 2.1761, 0.0, 0.5663, 3.3124], dtype=np.float64
        )
        self.actuator_gains = np.asarray(
            [800.0, 800.0, 800.0, 800.0, 500.0, 500.0, 500.0], dtype=np.float64
        )

        self.object_body_ids = []
        self.object_joint_ids = []
        self.object_qpos_addresses = []
        self.object_dof_addresses = []
        self.object_mocap_ids = []
        self.object_motion_modes = []
        self.object_radii = []
        for name in self.object_names:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise ValueError("scene has no object body '{}'".format(name))
            joint_id = int(self.model.body_jntadr[body_id])
            mocap_id = int(self.model.body_mocapid[body_id])
            has_free_joint = (
                joint_id >= 0
                and self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
            )
            if mocap_id < 0 and not has_free_joint:
                raise ValueError(
                    "object '{}' must be a mocap body or have a free joint".format(name)
                )
            self.object_body_ids.append(body_id)
            self.object_joint_ids.append(joint_id)
            self.object_qpos_addresses.append(
                int(self.model.jnt_qposadr[joint_id]) if has_free_joint else -1
            )
            self.object_dof_addresses.append(
                int(self.model.jnt_dofadr[joint_id]) if has_free_joint else -1
            )
            self.object_mocap_ids.append(mocap_id)
            self.object_motion_modes.append(
                "kinematic" if mocap_id >= 0 else "dynamic"
            )
            geom_start = int(self.model.body_geomadr[body_id])
            geom_count = int(self.model.body_geomnum[body_id])
            radius = max(
                [float(self.model.geom_rbound[i]) for i in range(geom_start, geom_start + geom_count)]
                or [0.035]
            )
            self.object_radii.append(radius)
        self.object_radii = np.asarray(self.object_radii, dtype=np.float64)

        self.relaxed_ik_root = _default_relaxed_ik_root()
        wrapper_dir = self.relaxed_ik_root / "wrappers"
        settings_path = self.relaxed_ik_root / "configs" / "settings.yaml"
        library_path = self.relaxed_ik_root / "target" / "debug" / "librelaxed_ik_lib.so"
        for path in (wrapper_dir, settings_path, library_path):
            if not path.exists():
                raise FileNotFoundError("RelaxedIK dependency not found: {}".format(path))
        if str(wrapper_dir) not in sys.path:
            sys.path.insert(0, str(wrapper_dir))
        import python_wrapper

        self._relaxed_ik_class = python_wrapper.RelaxedIKRust
        self._relaxed_ik_library = python_wrapper.lib
        self._relaxed_ik_settings_path = settings_path
        self.relaxed_ik = None

        self.action_space = spaces.Box(
            low=-self.max_action_m,
            high=self.max_action_m,
            shape=(3,),
            dtype=np.float32,
        )
        float_box = lambda shape: spaces.Box(
            low=-np.inf, high=np.inf, shape=shape, dtype=np.float32
        )
        self.observation_space = spaces.Dict(
            {
                "ee_position": float_box((3,)),
                "ee_velocity": float_box((3,)),
                "joint_position": float_box((7,)),
                "goal_position": float_box((3,)),
                "goal_relative": float_box((3,)),
                "objects_relative": float_box((self.max_objects, 4)),
                "object_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.max_objects,), dtype=np.float32
                ),
            }
        )
        self.goal_index = 0
        self.step_count = 0
        self._previous_ee_position = np.zeros(3, dtype=np.float64)
        self._initial_object_z = np.zeros(len(self.object_names), dtype=np.float64)
        self.np_random = np.random.default_rng(seed)

    def _arm_qpos(self):
        return self.data.qpos[self.arm_qpos_addresses].copy()

    def _ee_position(self):
        return self.data.site_xpos[self.ee_site_id].copy()

    def _goal_position(self):
        position = self.data.xpos[self.object_body_ids[self.goal_index]].copy()
        position[2] += self.goal_hover_m
        return position

    def body_position(self, name):
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, str(name)
        )
        if body_id < 0:
            raise ValueError("scene has no body '{}'".format(name))
        return self.data.xpos[body_id].copy()

    def _reset_physics(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_addresses] = self.nominal_arm_qpos
        self.data.qvel[self.arm_dof_addresses] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._initial_object_z = np.asarray(
            [self.data.xpos[body_id][2] for body_id in self.object_body_ids], dtype=np.float64
        )

    def _randomize_objects(self):
        if not self.randomize_layout:
            return
        positions = []
        x_bounds, y_bounds = self.workspace_bounds
        for index, (qpos_address, dof_address, mocap_id) in enumerate(
            zip(
                self.object_qpos_addresses,
                self.object_dof_addresses,
                self.object_mocap_ids,
            )
        ):
            for _ in range(500):
                xy = np.asarray(
                    [
                        self.np_random.uniform(x_bounds[0], x_bounds[1]),
                        self.np_random.uniform(y_bounds[0], y_bounds[1]),
                    ],
                    dtype=np.float64,
                )
                radius = float(self.object_radii[index])
                if all(
                    np.linalg.norm(xy - other_xy)
                    >= radius + other_radius + self.min_object_separation_m
                    for other_xy, other_radius in positions
                ):
                    positions.append((xy, radius))
                    break
            else:
                raise RuntimeError("could not sample a collision-free object layout")
            position = [xy[0], xy[1], self._initial_object_z[index]]
            if mocap_id >= 0:
                self.data.mocap_pos[mocap_id] = position
                self.data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]
            else:
                self.data.qpos[qpos_address : qpos_address + 3] = position
                self.data.qpos[qpos_address + 3 : qpos_address + 7] = [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                self.data.qvel[dof_address : dof_address + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _set_object_xy(self, object_xy):
        """Place objects at an explicit XY layout while preserving scene Z."""
        positions = np.asarray(object_xy, dtype=np.float64)
        expected_shape = (len(self.object_names), 2)
        if positions.shape != expected_shape:
            raise ValueError(
                "object_xy has shape {}; expected {}".format(
                    positions.shape, expected_shape
                )
            )
        if not np.all(np.isfinite(positions)):
            raise ValueError("object_xy contains non-finite coordinates")

        for index, (xy, qpos_address, dof_address, mocap_id) in enumerate(
            zip(
                positions,
                self.object_qpos_addresses,
                self.object_dof_addresses,
                self.object_mocap_ids,
            )
        ):
            position = [xy[0], xy[1], self._initial_object_z[index]]
            if mocap_id >= 0:
                self.data.mocap_pos[mocap_id] = position
                self.data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]
            else:
                self.data.qpos[qpos_address : qpos_address + 3] = position
                self.data.qpos[qpos_address + 3 : qpos_address + 7] = [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                self.data.qvel[dof_address : dof_address + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _recreate_relaxed_ik(self):
        """Start velocity IK from a clean goal state for every episode."""
        if self.relaxed_ik is not None and getattr(self.relaxed_ik, "obj", None):
            self._relaxed_ik_library.relaxed_ik_free(self.relaxed_ik.obj)
            self.relaxed_ik.obj = None
        # This RelaxedIK version resolves configs/urdfs from the process CWD.
        with _working_directory(self.relaxed_ik_root):
            self.relaxed_ik = self._relaxed_ik_class(
                str(self._relaxed_ik_settings_path)
            )

    def _observation(self):
        ee_position = self._ee_position()
        goal_position = self._goal_position()
        elapsed = max(float(self.model.opt.timestep) * float(self.frame_skip), 1e-9)
        ee_velocity = (ee_position - self._previous_ee_position) / elapsed
        objects = np.zeros((self.max_objects, 4), dtype=np.float32)
        mask = np.zeros(self.max_objects, dtype=np.float32)
        for index, body_id in enumerate(self.object_body_ids):
            objects[index, :3] = self.data.xpos[body_id] - ee_position
            objects[index, 3] = self.object_radii[index]
            mask[index] = 1.0
        return {
            "ee_position": ee_position.astype(np.float32),
            "ee_velocity": ee_velocity.astype(np.float32),
            "joint_position": self._arm_qpos().astype(np.float32),
            "goal_position": goal_position.astype(np.float32),
            "goal_relative": (goal_position - ee_position).astype(np.float32),
            "objects_relative": objects,
            "object_mask": mask,
        }

    def _is_collision(self):
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first = self.model.geom(contact.geom1).name or ""
            second = self.model.geom(contact.geom2).name or ""
            names = {first, second}
            if "floor" in names:
                continue
            if "tabletop" in names and any(name.startswith("manip_object") for name in names):
                continue
            return True
        return False

    def _apply_joint_target(self, target):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            return False
        current = self._arm_qpos()
        joint_ranges = self.model.jnt_range[self.arm_joint_ids]
        if np.any(target < joint_ranges[:, 0]) or np.any(
            target > joint_ranges[:, 1]
        ):
            return False
        if np.max(np.abs(target - current)) > 0.30:
            return False
        for _ in range(self.frame_skip):
            mujoco.mj_forward(self.model, self.data)
            gravity_compensation = (
                self.data.qfrc_bias[self.arm_dof_addresses] / self.actuator_gains
            )
            self.data.ctrl[:7] = target + gravity_compensation
            mujoco.mj_step(self.model, self.data)
        return True

    def _solve_cartesian_action(self, action):
        try:
            joint_target = self.relaxed_ik.solve_velocity(
                action.tolist(), [0.0, 0.0, 0.0], [0.0] * 6
            )
            return self._apply_joint_target(joint_target)
        except Exception:
            return False

    def prepare_start(
        self,
        target_position=None,
        random_steps=0,
        max_steps=40,
        tolerance_m=0.035,
    ):
        target = (
            None
            if target_position is None
            else np.asarray(target_position, dtype=np.float64).reshape(3)
        )
        performed_steps = 0
        valid = True
        reached = target is None
        attempts = int(random_steps) if target is None else int(max_steps)
        for _ in range(max(attempts, 0)):
            if target is None:
                direction = self.np_random.normal(size=3)
                direction[2] *= 0.35
                action = direction / max(float(np.linalg.norm(direction)), 1e-12)
                action *= self.max_action_m
            else:
                delta = target - self._ee_position()
                distance = float(np.linalg.norm(delta))
                if distance <= tolerance_m:
                    reached = True
                    break
                action = delta / max(distance, 1e-12) * min(
                    distance, self.max_action_m
                )

            before_joint = self._arm_qpos()
            valid = self._solve_cartesian_action(action)
            performed_steps += 1
            joint_delta = float(
                np.max(np.abs(self._arm_qpos() - before_joint))
            )
            if (
                not valid
                or self._is_collision()
                or joint_delta > self.dangerous_joint_delta_rad
            ):
                valid = False
                break

        if target is not None and not reached:
            reached = bool(
                np.linalg.norm(target - self._ee_position()) <= tolerance_m
            )
        self.step_count = 0
        self._previous_ee_position = self._ee_position()
        observation = self._observation()
        self._previous_ee_position = observation["ee_position"].astype(np.float64)
        return observation, {
            "ok": bool(valid and reached),
            "steps": performed_steps,
            "target_reached": bool(reached),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        options = options or {}
        self._reset_physics()
        explicit_layout = options.get("object_xy")
        if explicit_layout is None:
            self._randomize_objects()
        else:
            self._set_object_xy(explicit_layout)
        requested_goal = options.get("goal_index")
        self.goal_index = (
            int(requested_goal)
            if requested_goal is not None
            else int(self.np_random.integers(0, len(self.object_names)))
        )
        if self.goal_index < 0 or self.goal_index >= len(self.object_names):
            raise ValueError("goal_index is outside object_names")
        self.step_count = 0
        self._recreate_relaxed_ik()
        self._previous_ee_position = self._ee_position()
        observation = self._observation()
        self._previous_ee_position = observation["ee_position"].astype(np.float64)
        return observation, {
            "goal_index": self.goal_index,
            "goal_name": self.object_names[self.goal_index],
            "goal_distance_m": float(np.linalg.norm(observation["goal_relative"])),
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(3)
        action_norm = float(np.linalg.norm(action))
        if action_norm > self.max_action_m:
            action *= self.max_action_m / max(action_norm, 1e-12)

        before = self._ee_position()
        before_joint = self._arm_qpos()
        ik_valid = self._solve_cartesian_action(action)
        after_joint = self._arm_qpos()
        max_joint_delta = float(np.max(np.abs(after_joint - before_joint)))
        dangerous_joint_motion = bool(
            max_joint_delta > self.dangerous_joint_delta_rad
        )
        self.step_count += 1
        observation = self._observation()
        after = observation["ee_position"].astype(np.float64)
        self._previous_ee_position = after

        goal_distance = float(np.linalg.norm(observation["goal_relative"]))
        collision = self._is_collision()
        joint_limited = bool(
            np.any(self._arm_qpos() <= self.model.jnt_range[self.arm_joint_ids, 0] + 1e-3)
            or np.any(self._arm_qpos() >= self.model.jnt_range[self.arm_joint_ids, 1] - 1e-3)
        )
        reached = bool(goal_distance <= self.goal_radius_m)
        safe_reached = bool(
            reached
            and ik_valid
            and not collision
            and not joint_limited
            and not dangerous_joint_motion
        )
        truncated = bool(self.step_count >= self.max_episode_steps)

        cost_components = {
            "time": 1.0,
            "effort": 0.05 * action_norm / max(self.max_action_m, 1e-9),
            "collision": 25.0 if collision else 0.0,
            "joint_limit": 10.0 if joint_limited else 0.0,
            "ik_failure": 25.0 if not ik_valid else 0.0,
            "dangerous_joint_motion": (
                15.0 if dangerous_joint_motion else 0.0
            ),
        }
        cost = float(sum(cost_components.values()))
        if safe_reached:
            cost = 0.0
        reward = -cost
        info = {
            "cost": cost,
            "cost_components": cost_components,
            "goal_index": self.goal_index,
            "goal_name": self.object_names[self.goal_index],
            "goal_distance_m": goal_distance,
            "collision": collision,
            "joint_limited": joint_limited,
            "ik_valid": ik_valid,
            "dangerous_joint_motion": dangerous_joint_motion,
            "max_joint_delta_rad": max_joint_delta,
            "requested_action_xyz": action.astype(float).tolist(),
            "executed_ee_delta_xyz": (after - before).astype(float).tolist(),
        }
        return observation, reward, safe_reached, truncated, info

    def close(self):
        if self.relaxed_ik is not None and getattr(self.relaxed_ik, "obj", None):
            self._relaxed_ik_library.relaxed_ik_free(self.relaxed_ik.obj)
            self.relaxed_ik.obj = None
        self.relaxed_ik = None
        self.data = None
        self.model = None
