#!/usr/bin/env python3
"""POMDP shared-autonomy baseline following hindsight optimization.

This node intentionally implements the core algorithm only:

1. Maintain a belief over candidate goals.
2. Update that belief from user joystick input with a MaxEnt-style observatio
n model.
3. Select assistance by minimizing expected goal-conditioned cost-to-go.

Task confirmation, takeover policy, and experiment logging live outside this
node.  No special-case gates or task-specific intent modes are applied here.
"""

import json
import math
import os
import sys
import threading
import heapq
from datetime import datetime

import numpy as np
import rospy
import yaml
from intera_core_msgs.msg import EndpointState
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32MultiArray, MultiArrayDimension, String
from vision_msgs.msg import Detection2DArray


def _parse_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _norm(vec):
    return float(np.linalg.norm(np.asarray(vec, dtype=np.float64)))


def _unit(vec):
    arr = np.asarray(vec, dtype=np.float64)
    norm = _norm(arr)
    if norm < 1e-9:
        return None
    return arr / norm


class POMDPOnlineNode(object):
    def __init__(self):
        rospy.init_node("pomdp_online_node")

        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.end_effector_topic = str(
            rospy.get_param("~end_effector_topic", "/robot/limb/right/endpoint_state")
        ).strip()
        self.joy_topic = str(rospy.get_param("~joy_topic", "joy")).strip()
        self.candidates_topic = str(rospy.get_param("~candidates_topic", "/hybrid_grasp_registry/detections")).strip()
        self.allowed_ids_topic = str(rospy.get_param("~allowed_ids_topic", "/task_context/allowed_tag_ids")).strip()
        self.trial_context_topic = str(rospy.get_param("~trial_context_topic", "/user_study/trial_context")).strip()
        self.phase_topic = str(rospy.get_param("~phase_topic", "/task_context/phase")).strip()
        self.study_event_topic = str(rospy.get_param("~study_event_topic", "/user_study/events")).strip()
        self.top_goal_topic = str(rospy.get_param("~top_goal_topic", "/apriltag_intent_inference/top_goal")).strip()
        self.manual_label_state_topic = str(rospy.get_param("~manual_label_state_topic", "/sam_manual_labeler/state")).strip()
        self.object_map_yaml = os.path.expanduser(
            rospy.get_param("~object_map_yaml", os.path.join(package_root, "config", "apriltag_object_map.yaml"))
        )
        self.manual_label_yaml = os.path.expanduser(
            rospy.get_param("~manual_label_yaml", os.path.join(package_root, "config", "sandwich_manual_labels.yaml"))
        )
        self.user_model_yaml = os.path.expanduser(str(rospy.get_param("~user_model_yaml", "")).strip())
        self.output_namespace = str(rospy.get_param("~output_namespace", "/pomdp")).strip().rstrip("/")
        if not self.output_namespace.startswith("/"):
            self.output_namespace = "/" + self.output_namespace
        self.log_dir = os.path.expanduser(rospy.get_param("~log_dir", os.path.join(package_root, "logs")))
        self.log_predictions = _parse_bool(rospy.get_param("~log_predictions", True))

        self.publish_rate_hz = float(rospy.get_param("~publish_rate_hz", 5.0))
        self.confidence_threshold = float(rospy.get_param("~confidence_threshold", 0.60))
        self.temperature = max(1e-6, float(rospy.get_param("~temperature", 0.35)))
        self.belief_stickiness = max(0.0, min(1.0, float(rospy.get_param("~belief_stickiness", 0.90))))
        self.likelihood_floor = max(0.0, float(rospy.get_param("~likelihood_floor", 1e-4)))

        self.distance_weight = float(rospy.get_param("~distance_weight", 2.0))
        self.progress_weight = float(rospy.get_param("~progress_weight", 14.0))
        self.joystick_alignment_weight = float(rospy.get_param("~joystick_alignment_weight", 2.0))
        self.user_action_step_m = float(rospy.get_param("~user_action_step_m", 0.025))

        self.action_step_m = float(rospy.get_param("~action_step_m", 0.025))
        self.assistance_blend = max(0.0, min(1.0, float(rospy.get_param("~assistance_blend", 0.35))))
        self.human_authority_guard_enabled = _parse_bool(
            rospy.get_param("~human_authority_guard_enabled", True))
        self.human_authority_guard_max_angle_deg = max(
            0.0, min(180.0, float(rospy.get_param("~human_authority_guard_max_angle_deg", 60.0))))
        self.qmdp_cost_distance_weight = float(rospy.get_param("~qmdp_cost_distance_weight", 1.0))
        self.qmdp_cost_effort_weight = float(rospy.get_param("~qmdp_cost_effort_weight", 0.05))
        self.qmdp_cost_user_deviation_weight = float(rospy.get_param("~qmdp_cost_user_deviation_weight", 0.05))
        self.qmdp_cost_z_weight = float(rospy.get_param("~qmdp_cost_z_weight", 0.0))
        self.qmdp_action_directions = max(4, int(rospy.get_param("~qmdp_action_directions", 8)))
        self.qmdp_include_goal_directions = _parse_bool(rospy.get_param("~qmdp_include_goal_directions", True))
        self.qmdp_use_z_action = _parse_bool(rospy.get_param("~qmdp_use_z_action", False))
        self.qmdp_q_backend = str(rospy.get_param("~qmdp_q_backend", "analytical")).strip().lower()
        self.learned_q_checkpoint = os.path.expanduser(str(
            rospy.get_param("~learned_q_checkpoint", "")).strip())
        self.learned_q_device = str(rospy.get_param("~learned_q_device", "cpu")).strip()
        self.learned_q_shadow_mode = _parse_bool(rospy.get_param("~learned_q_shadow_mode", False))
        self.learned_q_phases = set(
            value.strip() for value in str(
                rospy.get_param("~learned_q_phases", "select_sandwich_item")
            ).replace(",", " ").split() if value.strip())
        self.learned_q_ood_zmax = max(0.0, float(rospy.get_param("~learned_q_ood_zmax", 12.0)))
        self.learned_q_z_offset_m = float(rospy.get_param("~learned_q_z_offset_m", 0.96))
        self.learned_q_goal_hover_m = float(rospy.get_param("~learned_q_goal_hover_m", 0.10))
        self.joint_state_topic = str(rospy.get_param("~joint_state_topic", "/robot/joint_states")).strip()
        self.joint_state_max_age_sec = max(0.0, float(rospy.get_param("~joint_state_max_age_sec", 1.0)))
        self.use_grid_cost_to_go = _parse_bool(rospy.get_param("~use_grid_cost_to_go", True))
        self.grid_resolution_m = max(0.005, float(rospy.get_param("~grid_resolution_m", 0.015)))
        self.grid_workspace_margin_m = max(0.02, float(rospy.get_param("~grid_workspace_margin_m", 0.15)))
        self.grid_obstacle_inflation_m = max(0.0, float(rospy.get_param("~grid_obstacle_inflation_m", 0.025)))
        self.grid_obstacle_cost = max(0.0, float(rospy.get_param("~grid_obstacle_cost", 30.0)))
        self.grid_default_object_radius_m = max(0.005, float(rospy.get_param("~grid_default_object_radius_m", 0.035)))
        self.grid_max_cells = max(100, int(rospy.get_param("~grid_max_cells", 40000)))

        self.joystick_direction_threshold = float(rospy.get_param("~joystick_direction_threshold", 0.10))
        self.joystick_direction_x_axis = int(rospy.get_param("~joystick_direction_x_axis", 1))
        self.joystick_direction_y_axis = int(rospy.get_param("~joystick_direction_y_axis", 0))
        self.joystick_direction_x_sign = float(rospy.get_param("~joystick_direction_x_sign", 1.0))
        self.joystick_direction_y_sign = float(rospy.get_param("~joystick_direction_y_sign", 1.0))

        self.reset_events = set(
            item.strip().lower()
            for item in str(
                rospy.get_param(
                    "~reset_events",
                    "trial_start,start_intent_trial,end_intent_trial,context_changed,confirm_cancel,auto_complete,grasp_complete,release_complete",
                )
            ).replace(",", " ").split()
            if item.strip()
        )

        self.label_to_meta, self.tag_id_to_meta = self._load_object_map()
        self.manual_label_map = self._load_manual_label_map()
        self.manual_label_signature = self._manual_label_signature(self.manual_label_map)
        self._load_user_model()

        self.learned_q_backend = None
        self.learned_q_load_error = ""
        if self.qmdp_q_backend == "learned" or self.learned_q_shadow_mode:
            try:
                src_dir = os.path.join(package_root, "src")
                if src_dir not in sys.path:
                    sys.path.insert(0, src_dir)
                from learned_q.online_backend import LearnedQBackend
                self.learned_q_backend = LearnedQBackend(
                    self.learned_q_checkpoint, self.learned_q_device, self.learned_q_ood_zmax)
            except Exception as exc:
                self.learned_q_load_error = "{}: {}".format(type(exc).__name__, exc)
                rospy.logerr("[pomdp] learned-Q unavailable: %s", self.learned_q_load_error)

        os.makedirs(self.log_dir, exist_ok=True)
        self.log_handle = None
        if self.log_predictions:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_path = os.path.join(self.log_dir, "pomdp_predictions_{}.jsonl".format(stamp))
            self.log_handle = open(self.log_path, "a", encoding="utf-8")
        else:
            self.log_path = ""

        self.lock = threading.RLock()
        self.latest_ee = None
        self.latest_ee_velocity = np.zeros(3, dtype=np.float64)
        self.latest_joint_position = None
        self.latest_joint_time = None
        self.latest_axes = []
        self.candidates = []
        self.allowed_tag_ids = set()
        self.current_context = {}
        self.current_phase = ""
        self.current_trial_key = ""
        self.top_goal_label = ""
        self.last_prediction_id = ""
        self.belief = {}
        self.value_map_key = None
        self.value_maps = {}
        self.value_grid_meta = {}

        self.prediction_pub = rospy.Publisher(self.output_namespace + "/prediction", String, queue_size=10)
        self.predicted_intent_pub = rospy.Publisher(self.output_namespace + "/predicted_intent", String, queue_size=10)
        self.confidence_pub = rospy.Publisher(self.output_namespace + "/confidence", Float32, queue_size=10)
        self.assisted_action_pub = rospy.Publisher(self.output_namespace + "/assisted_action_xyz", Float32MultiArray, queue_size=10)
        self.distribution_pub = rospy.Publisher(self.output_namespace + "/distribution", Float32MultiArray, queue_size=10)
        self.distribution_labels_pub = rospy.Publisher(self.output_namespace + "/distribution_labels", Int32MultiArray, queue_size=10)
        self.agreement_pub = rospy.Publisher(self.output_namespace + "/agrees_with_online", Bool, queue_size=10)
        self.status_pub = rospy.Publisher(self.output_namespace + "/status", String, queue_size=10)

        rospy.Subscriber(self.end_effector_topic, EndpointState, self._ee_cb, queue_size=50)
        rospy.Subscriber(self.joint_state_topic, JointState, self._joint_state_cb, queue_size=50)
        rospy.Subscriber(self.joy_topic, Joy, self._joy_cb, queue_size=50)
        rospy.Subscriber(self.candidates_topic, Detection2DArray, self._candidates_cb, queue_size=1)
        rospy.Subscriber(self.allowed_ids_topic, Int32MultiArray, self._allowed_ids_cb, queue_size=1)
        rospy.Subscriber(self.trial_context_topic, String, self._trial_context_cb, queue_size=10)
        rospy.Subscriber(self.phase_topic, String, self._phase_cb, queue_size=10)
        rospy.Subscriber(self.study_event_topic, String, self._study_event_cb, queue_size=50)
        rospy.Subscriber(self.top_goal_topic, String, self._top_goal_cb, queue_size=10)
        rospy.Subscriber(self.manual_label_state_topic, String, self._manual_label_state_cb, queue_size=10)
        rospy.Timer(rospy.Duration(1.0 / max(0.5, self.publish_rate_hz)), self._tick)
        rospy.on_shutdown(self._shutdown)
        rospy.loginfo("[pomdp] online node started namespace=%s log=%s", self.output_namespace, self.log_path)

    def _load_object_map(self):
        if not self.object_map_yaml or not os.path.exists(self.object_map_yaml):
            return {}, {}
        with open(self.object_map_yaml, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        entries = raw.get("tag_objects") or raw.get("candidate_objects") or {}
        label_map = {}
        tag_id_map = {}
        for key, meta in entries.items():
            if not isinstance(meta, dict):
                continue
            tag_id = str(key).strip()
            data = dict(meta)
            data["candidate_id"] = tag_id
            tag_id_map[tag_id] = data
            label = str(meta.get("grasp_complete_label") or "").strip()
            if label:
                label_map[label] = data
        return label_map, tag_id_map

    def _load_manual_label_map(self, quiet=False):
        if not self.manual_label_yaml or not os.path.exists(self.manual_label_yaml):
            return {}
        try:
            with open(self.manual_label_yaml, "r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle) or {}
        except Exception as exc:
            if not quiet:
                rospy.logwarn("[pomdp] failed to read manual label yaml %s: %s", self.manual_label_yaml, exc)
            return {}
        objects = raw.get("objects") if isinstance(raw.get("objects"), dict) else {}
        result = {}
        for key, value in objects.items():
            if not isinstance(value, dict):
                continue
            center_xy = value.get("center_xy")
            if not isinstance(center_xy, (list, tuple)) or len(center_xy) < 2:
                continue
            try:
                result[str(key)] = {
                    "center_xy": np.array([float(center_xy[0]), float(center_xy[1])], dtype=np.float64),
                    "radius_m": max(
                        self.grid_default_object_radius_m,
                        float(value.get("observed_radius_m", self.grid_default_object_radius_m)),
                    ),
                    "object_name": str(value.get("object_name") or ""),
                }
            except Exception:
                continue
        if result and not quiet:
            rospy.loginfo("[pomdp] loaded %d manual label footprints from %s", len(result), self.manual_label_yaml)
        return result

    def _manual_label_signature(self, label_map):
        signature = []
        for candidate_id, item in sorted((label_map or {}).items()):
            xy = item.get("center_xy")
            signature.append(
                (
                    str(candidate_id),
                    round(float(xy[0]), 4),
                    round(float(xy[1]), 4),
                    round(float(item.get("radius_m", self.grid_default_object_radius_m)), 4),
                )
            )
        return tuple(signature)

    def _load_user_model(self):
        if not self.user_model_yaml or not os.path.exists(self.user_model_yaml):
            return
        try:
            with open(self.user_model_yaml, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except Exception as exc:
            rospy.logwarn("[pomdp] failed to read user model yaml %s: %s", self.user_model_yaml, exc)
            return
        weights = data.get("weights") if isinstance(data.get("weights"), dict) else data
        for attr, key in (
            ("distance_weight", "distance_weight"),
            ("progress_weight", "progress_weight"),
            ("joystick_alignment_weight", "joystick_alignment_weight"),
            ("temperature", "temperature"),
            ("user_action_step_m", "user_action_step_m"),
        ):
            if key not in weights:
                continue
            try:
                value = float(weights[key])
            except Exception:
                continue
            if attr == "temperature":
                value = max(1e-6, value)
            setattr(self, attr, value)

    def _reset_belief_locked(self):
        self.last_prediction_id = ""
        self.belief = {}

    def _candidate_allowed(self, label):
        if not self.allowed_tag_ids:
            return True
        try:
            return int(label) in self.allowed_tag_ids
        except Exception:
            return False

    def _candidate_id_for_label(self, label):
        value = str(label or "").strip()
        if not value:
            return ""
        if value in self.tag_id_to_meta:
            return value
        meta = self.label_to_meta.get(value, {})
        return str(meta.get("candidate_id") or "").strip()

    def _ee_cb(self, msg):
        with self.lock:
            self.latest_ee = msg.pose
            self.latest_ee_velocity = np.asarray([
                msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z], dtype=np.float64)

    def _joint_state_cb(self, msg):
        by_name = {str(name): float(value) for name, value in zip(msg.name, msg.position)}
        names = ["right_j{}".format(index) for index in range(7)]
        if not all(name in by_name for name in names):
            return
        with self.lock:
            self.latest_joint_position = np.asarray([by_name[name] for name in names], dtype=np.float64)
            self.latest_joint_time = rospy.Time.now()

    def _joy_cb(self, msg):
        with self.lock:
            self.latest_axes = list(msg.axes)

    def _candidates_cb(self, msg):
        parsed = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            label = str(int(hyp.id))
            pose = hyp.pose.pose
            xyz = np.array(
                [float(pose.position.x), float(pose.position.y), float(pose.position.z)],
                dtype=np.float64,
            )
            meta = self.tag_id_to_meta.get(label, {})
            parsed.append(
                {
                    "candidate_id": label,
                    "xyz": xyz,
                    "object_name": str(meta.get("object_name") or meta.get("name") or ""),
                    "category": str(meta.get("category") or ""),
                    "skill": str(meta.get("task_suitability") or meta.get("skill") or ""),
                }
            )
        parsed.sort(key=lambda item: int(item["candidate_id"]) if item["candidate_id"].lstrip("-").isdigit() else item["candidate_id"])
        with self.lock:
            self.candidates = parsed

    def _allowed_ids_cb(self, msg):
        with self.lock:
            next_allowed = set(int(v) for v in list(msg.data))
            if next_allowed != self.allowed_tag_ids:
                self._reset_belief_locked()
            self.allowed_tag_ids = next_allowed

    def _trial_context_cb(self, msg):
        try:
            context = json.loads(str(msg.data))
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "[pomdp] bad trial context json: %s", exc)
            return
        with self.lock:
            old_key = self.current_trial_key
            self.current_context = context
            self.current_trial_key = "{}::{}".format(
                str(context.get("active_task_id") or ""),
                str(context.get("active_step_id") or ""),
            )
            if self.current_trial_key != old_key:
                self._reset_belief_locked()

    def _phase_cb(self, msg):
        with self.lock:
            self.current_phase = str(msg.data).strip()

    def _study_event_cb(self, msg):
        try:
            payload = json.loads(str(msg.data))
        except Exception:
            return
        name = str(payload.get("event") or payload.get("name") or "").strip().lower()
        if name in self.reset_events:
            with self.lock:
                self._reset_belief_locked()

    def _top_goal_cb(self, msg):
        with self.lock:
            self.top_goal_label = str(msg.data).strip()

    def _manual_label_state_cb(self, msg):
        try:
            payload = json.loads(str(msg.data))
        except Exception:
            return
        if not payload.get("enabled", False):
            return
        next_map = self._load_manual_label_map(quiet=True)
        next_signature = self._manual_label_signature(next_map)
        with self.lock:
            if next_signature and next_signature != self.manual_label_signature:
                self.manual_label_map = next_map
                self.manual_label_signature = next_signature
                self.value_map_key = None
                self.value_maps = {}
                self.value_grid_meta = {}
                rospy.loginfo("[pomdp] refreshed manual label footprints count=%d", len(next_map))

    def _joystick_xy_locked(self):
        axes = self.latest_axes
        if not axes:
            return None
        if self.joystick_direction_x_axis < 0 or self.joystick_direction_x_axis >= len(axes):
            return None
        if self.joystick_direction_y_axis < 0 or self.joystick_direction_y_axis >= len(axes):
            return None
        vec = np.array(
            [
                float(axes[self.joystick_direction_x_axis]) * self.joystick_direction_x_sign,
                float(axes[self.joystick_direction_y_axis]) * self.joystick_direction_y_sign,
            ],
            dtype=np.float64,
        )
        mag = _norm(vec)
        if mag < self.joystick_direction_threshold:
            return None
        return vec / mag, min(mag, 1.0)

    def _softmax(self, scores):
        values = np.asarray(scores, dtype=np.float64) / self.temperature
        values = values - float(np.max(values))
        exp_values = np.exp(values)
        total = float(np.sum(exp_values))
        if total <= 1e-12:
            return np.ones(len(scores), dtype=np.float64) / float(max(1, len(scores)))
        return exp_values / total

    def _allowed_candidates_locked(self):
        return [item for item in self.candidates if self._candidate_allowed(item["candidate_id"])]

    def _score_candidates(self, current, candidates, joystick):
        joy_unit = joystick[0] if joystick is not None else None
        joy_mag = joystick[1] if joystick is not None else 0.0
        user_step_xy = np.zeros(2, dtype=np.float64)
        if joy_unit is not None:
            user_step_xy = np.asarray(joy_unit, dtype=np.float64) * self.user_action_step_m * joy_mag
        next_user = np.asarray(current, dtype=np.float64).copy()
        next_user[:2] += user_step_xy

        rows = []
        for candidate in candidates:
            goal = candidate["xyz"]
            to_goal_xy = np.asarray(goal[:2] - current[:2], dtype=np.float64)
            current_dist = _norm(to_goal_xy)
            next_dist = _norm(np.asarray(goal[:2] - next_user[:2], dtype=np.float64))
            current_cost = self._candidate_cost_to_go(candidate, current[:2])
            next_cost = self._candidate_cost_to_go(candidate, next_user[:2])
            euclidean_progress = current_dist - next_dist
            cost_progress = current_cost - next_cost
            to_goal_unit = _unit(to_goal_xy)
            joystick_alignment = 0.0
            if joy_unit is not None and to_goal_unit is not None:
                joystick_alignment = float(np.dot(joy_unit, to_goal_unit))
            score = (
                self.progress_weight * cost_progress
                + self.joystick_alignment_weight * joystick_alignment
            )
            rows.append(
                {
                    "candidate": candidate,
                    "score": float(score),
                    "current_distance_m": float(current_dist),
                    "next_user_distance_m": float(next_dist),
                    "current_cost_to_go": float(current_cost),
                    "next_user_cost_to_go": float(next_cost),
                    "user_progress_m": float(euclidean_progress),
                    "cost_progress": float(cost_progress),
                    "joystick_alignment": float(joystick_alignment),
                }
            )
        return rows

    def _belief_vector_locked(self, labels):
        labels = [str(label) for label in labels]
        if not labels:
            return []
        uniform = 1.0 / float(len(labels))
        values = np.asarray([float(self.belief.get(label, uniform)) for label in labels], dtype=np.float64)
        values = np.maximum(values, 0.0)
        total = float(np.sum(values))
        if total <= 1e-12:
            values = np.ones(len(labels), dtype=np.float64) * uniform
        else:
            values = values / total
        self.belief = {label: float(prob) for label, prob in zip(labels, values)}
        return [float(v) for v in values]

    def _belief_update_locked(self, labels, likelihoods):
        labels = [str(label) for label in labels]
        if not labels:
            return []
        likelihood = np.asarray(likelihoods, dtype=np.float64)
        likelihood = np.maximum(likelihood, float(self.likelihood_floor))
        likelihood = likelihood / max(float(np.sum(likelihood)), 1e-12)

        uniform_prob = 1.0 / float(len(labels))
        previous = np.asarray([float(self.belief.get(label, uniform_prob)) for label in labels], dtype=np.float64)
        previous = np.maximum(previous, 0.0)
        previous = previous / max(float(np.sum(previous)), 1e-12)
        prior = float(self.belief_stickiness) * previous + (1.0 - float(self.belief_stickiness)) * uniform_prob
        posterior = prior * likelihood
        posterior = posterior / max(float(np.sum(posterior)), 1e-12)
        self.belief = {label: float(prob) for label, prob in zip(labels, posterior)}
        return [float(v) for v in posterior]

    def _human_action(self, joystick):
        if joystick is None:
            return np.zeros(3, dtype=np.float64)
        return np.array([joystick[0][0], joystick[0][1], 0.0], dtype=np.float64) * self.action_step_m * joystick[1]

    def _candidate_actions(self, current, scored, joystick):
        actions = [np.zeros(3, dtype=np.float64)]
        human = self._human_action(joystick)
        if _norm(human[:2]) > 1e-9:
            actions.append(human)
        for idx in range(self.qmdp_action_directions):
            angle = 2.0 * math.pi * float(idx) / float(self.qmdp_action_directions)
            actions.append(np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64) * self.action_step_m)
        if self.qmdp_include_goal_directions:
            for item in scored:
                to_goal = np.asarray(item["candidate"]["xyz"] - current, dtype=np.float64)
                if not self.qmdp_use_z_action:
                    to_goal[2] = 0.0
                unit = _unit(to_goal)
                if unit is not None:
                    actions.append(unit * self.action_step_m)
        unique = []
        for action in actions:
            if not self.qmdp_use_z_action:
                action = np.asarray(action, dtype=np.float64).copy()
                action[2] = 0.0
            if not any(_norm(action - existing) < 1e-6 for existing in unique):
                unique.append(action)
        return unique

    def _candidate_footprint(self, candidate):
        candidate_id = str(candidate.get("candidate_id") or "")
        manual = self.manual_label_map.get(candidate_id)
        if manual is not None:
            return {
                "candidate_id": candidate_id,
                "xy": np.asarray(manual["center_xy"], dtype=np.float64),
                "radius_m": float(manual["radius_m"]),
            }
        xyz = candidate.get("xyz")
        if xyz is None:
            return None
        return {
            "candidate_id": candidate_id,
            "xy": np.asarray(xyz[:2], dtype=np.float64),
            "radius_m": float(self.grid_default_object_radius_m),
        }

    def _value_map_cache_key(self, candidates):
        parts = []
        for candidate in candidates:
            footprint = self._candidate_footprint(candidate)
            if footprint is None:
                continue
            xy = footprint["xy"]
            parts.append(
                (
                    str(footprint["candidate_id"]),
                    round(float(xy[0]), 4),
                    round(float(xy[1]), 4),
                    round(float(footprint["radius_m"]), 4),
                )
            )
        return (
            tuple(sorted(parts)),
            round(float(self.grid_resolution_m), 4),
            round(float(self.grid_workspace_margin_m), 4),
            round(float(self.grid_obstacle_inflation_m), 4),
            round(float(self.grid_obstacle_cost), 3),
        )

    def _ensure_value_maps(self, candidates, current):
        if not self.use_grid_cost_to_go:
            self.value_map_key = None
            self.value_maps = {}
            self.value_grid_meta = {}
            return False
        footprints = []
        for candidate in candidates:
            footprint = self._candidate_footprint(candidate)
            if footprint is not None:
                footprints.append(footprint)
        if not footprints:
            self.value_map_key = None
            self.value_maps = {}
            self.value_grid_meta = {}
            return False

        key = self._value_map_cache_key(candidates)
        if key == self.value_map_key and self.value_maps:
            return True

        points = [np.asarray(item["xy"], dtype=np.float64) for item in footprints]
        points.append(np.asarray(current[:2], dtype=np.float64))
        stacked = np.vstack(points)
        margin = float(self.grid_workspace_margin_m)
        min_x, min_y = np.min(stacked, axis=0) - margin
        max_x, max_y = np.max(stacked, axis=0) + margin
        res = float(self.grid_resolution_m)
        nx = int(math.ceil((max_x - min_x) / res)) + 1
        ny = int(math.ceil((max_y - min_y) / res)) + 1
        if nx <= 1 or ny <= 1 or nx * ny > self.grid_max_cells:
            rospy.logwarn_throttle(
                5.0,
                "[pomdp] grid value map skipped: size=%dx%d max_cells=%d",
                nx,
                ny,
                self.grid_max_cells,
            )
            self.value_map_key = None
            self.value_maps = {}
            self.value_grid_meta = {}
            return False

        xs = min_x + np.arange(nx, dtype=np.float64) * res
        ys = min_y + np.arange(ny, dtype=np.float64) * res
        xx, yy = np.meshgrid(xs, ys)
        maps = {}
        for goal in footprints:
            cell_cost = np.ones((ny, nx), dtype=np.float64)
            goal_id = str(goal["candidate_id"])
            for obstacle in footprints:
                if str(obstacle["candidate_id"]) == goal_id:
                    continue
                oxy, radius = obstacle["xy"], float(obstacle["radius_m"]) + self.grid_obstacle_inflation_m
                dist = np.sqrt((xx - float(oxy[0])) ** 2 + (yy - float(oxy[1])) ** 2)
                cell_cost[dist <= radius] += self.grid_obstacle_cost
            maps[goal_id] = self._dijkstra_value_map(goal["xy"], cell_cost, min_x, min_y, res)

        self.value_map_key = key
        self.value_maps = maps
        self.value_grid_meta = {
            "backend": "grid_dijkstra",
            "min_x": float(min_x),
            "min_y": float(min_y),
            "max_x": float(max_x),
            "max_y": float(max_y),
            "resolution_m": float(res),
            "nx": int(nx),
            "ny": int(ny),
            "obstacle_cost": float(self.grid_obstacle_cost),
            "obstacle_inflation_m": float(self.grid_obstacle_inflation_m),
        }
        return True

    def _grid_index(self, xy, min_x, min_y, res, nx, ny):
        ix = int(round((float(xy[0]) - min_x) / res))
        iy = int(round((float(xy[1]) - min_y) / res))
        if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
            return None
        return ix, iy

    def _dijkstra_value_map(self, goal_xy, cell_cost, min_x, min_y, res):
        ny, nx = cell_cost.shape
        start = self._grid_index(goal_xy, min_x, min_y, res, nx, ny)
        values = np.full((ny, nx), np.inf, dtype=np.float64)
        if start is None:
            return values
        sx, sy = start
        values[sy, sx] = 0.0
        heap = [(0.0, sx, sy)]
        neighbors = (
            (-1, 0, res),
            (1, 0, res),
            (0, -1, res),
            (0, 1, res),
            (-1, -1, res * math.sqrt(2.0)),
            (-1, 1, res * math.sqrt(2.0)),
            (1, -1, res * math.sqrt(2.0)),
            (1, 1, res * math.sqrt(2.0)),
        )
        while heap:
            cost, x, y = heapq.heappop(heap)
            if cost > values[y, x]:
                continue
            for dx, dy, step_cost in neighbors:
                nx_i, ny_i = x + dx, y + dy
                if nx_i < 0 or ny_i < 0 or nx_i >= nx or ny_i >= ny:
                    continue
                edge_cost = step_cost * 0.5 * (float(cell_cost[y, x]) + float(cell_cost[ny_i, nx_i]))
                next_cost = cost + edge_cost
                if next_cost < values[ny_i, nx_i]:
                    values[ny_i, nx_i] = next_cost
                    heapq.heappush(heap, (next_cost, nx_i, ny_i))
        return values

    def _grid_cost_to_go(self, candidate_id, next_xy, goal_xy):
        values = self.value_maps.get(str(candidate_id))
        meta = self.value_grid_meta
        if values is None or not meta:
            return None
        idx = self._grid_index(
            next_xy,
            float(meta["min_x"]),
            float(meta["min_y"]),
            float(meta["resolution_m"]),
            int(meta["nx"]),
            int(meta["ny"]),
        )
        if idx is None:
            return _norm(np.asarray(goal_xy, dtype=np.float64) - np.asarray(next_xy, dtype=np.float64)) + self.grid_workspace_margin_m
        ix, iy = idx
        value = float(values[iy, ix])
        if not math.isfinite(value):
            return _norm(np.asarray(goal_xy, dtype=np.float64) - np.asarray(next_xy, dtype=np.float64)) + self.grid_obstacle_cost
        return value

    def _candidate_cost_to_go(self, candidate, xy):
        goal = np.asarray(candidate["xyz"], dtype=np.float64)
        grid_cost = self._grid_cost_to_go(str(candidate["candidate_id"]), xy, goal[:2])
        if grid_cost is not None:
            return float(grid_cost)
        return _norm(np.asarray(goal[:2], dtype=np.float64) - np.asarray(xy, dtype=np.float64))

    def _goal_cost_to_go(self, current, action, candidate, human):
        next_state = np.asarray(current, dtype=np.float64) + np.asarray(action, dtype=np.float64)
        goal = np.asarray(candidate["xyz"], dtype=np.float64)
        xy_cost = self._candidate_cost_to_go(candidate, next_state[:2])
        z_distance = abs(float(goal[2] - next_state[2])) if self.qmdp_cost_z_weight > 0.0 else 0.0
        effort = _norm(action) / max(self.action_step_m, 1e-9)
        user_deviation = _norm(np.asarray(action, dtype=np.float64) - human) / max(self.action_step_m, 1e-9)
        return (
            self.qmdp_cost_distance_weight * xy_cost
            + self.qmdp_cost_z_weight * z_distance
            + self.qmdp_cost_effort_weight * effort
            + self.qmdp_cost_user_deviation_weight * user_deviation
        )

    def _blend_with_human_guard(self, human, best_action):
        blended = (1.0 - self.assistance_blend) * human + self.assistance_blend * best_action
        pre_guard_angle_deg = 0.0
        guard_triggered = False
        human_xy_norm = _norm(human[:2])
        blended_xy_norm = _norm(blended[:2])
        if human_xy_norm > 1e-9 and blended_xy_norm > 1e-9:
            dot = float(np.clip(np.dot(human[:2], blended[:2]) /
                               (human_xy_norm * blended_xy_norm), -1.0, 1.0))
            pre_guard_angle_deg = math.degrees(math.acos(dot))
            if (self.human_authority_guard_enabled
                    and pre_guard_angle_deg > self.human_authority_guard_max_angle_deg):
                ref_theta = math.atan2(float(human[1]), float(human[0]))
                out_theta = math.atan2(float(blended[1]), float(blended[0]))
                delta = math.atan2(math.sin(out_theta - ref_theta), math.cos(out_theta - ref_theta))
                limited = math.copysign(
                    math.radians(self.human_authority_guard_max_angle_deg),
                    delta if abs(delta) > 1e-12 else 1.0)
                blended[0] = blended_xy_norm * math.cos(ref_theta + limited)
                blended[1] = blended_xy_norm * math.sin(ref_theta + limited)
                guard_triggered = True
        return blended, {
            "human_authority_guard_enabled": bool(self.human_authority_guard_enabled),
            "human_authority_guard_triggered": bool(guard_triggered),
            "pre_guard_angle_deg": float(pre_guard_angle_deg),
            "post_guard_angle_deg": float(
                self.human_authority_guard_max_angle_deg if guard_triggered
                else pre_guard_angle_deg),
        }

    def _learned_q_action(self, current, scored, probs, joystick, joint_position, ee_velocity):
        if self.learned_q_backend is None:
            raise RuntimeError(self.learned_q_load_error or "learned_q_backend_not_loaded")
        if joint_position is None:
            raise RuntimeError("joint_state_missing")
        backend = self.learned_q_backend
        if len(scored) > backend.max_objects:
            raise RuntimeError("candidate_count_exceeds_checkpoint_max_objects")
        human = self._human_action(joystick)
        actions = self._candidate_actions(current, scored, joystick)
        actions = np.asarray(actions, dtype=np.float64)
        object_rows = np.zeros((backend.max_objects, 4), dtype=np.float32)
        object_mask = np.zeros(backend.max_objects, dtype=np.float32)
        mapped_current = np.asarray(current, dtype=np.float64).copy()
        mapped_current[2] += self.learned_q_z_offset_m
        by_object_name = {
            str(item["candidate"].get("object_name") or "").strip(): item
            for item in scored
        }
        ordered_objects = [
            by_object_name[name] for name in backend.object_names
            if name in by_object_name
        ]
        ordered_ids = {str(item["candidate"]["candidate_id"]) for item in ordered_objects}
        ordered_objects.extend(
            item for item in scored
            if str(item["candidate"]["candidate_id"]) not in ordered_ids
        )
        for index, item in enumerate(ordered_objects):
            object_position = np.asarray(item["candidate"]["xyz"], dtype=np.float64).copy()
            object_position[2] += self.learned_q_z_offset_m
            footprint = self._candidate_footprint(item["candidate"])
            object_rows[index, :3] = object_position - mapped_current
            object_rows[index, 3] = float(
                footprint["radius_m"] if footprint is not None else self.grid_default_object_radius_m)
            object_mask[index] = 1.0
        raw_states = []
        schema = backend.state_schema
        for item in scored:
            goal = np.asarray(item["candidate"]["xyz"], dtype=np.float64).copy()
            goal[2] += self.learned_q_z_offset_m + self.learned_q_goal_hover_m
            state = np.zeros(backend.state_dim, dtype=np.float32)
            state[slice(*schema["ee_position"])] = mapped_current
            state[slice(*schema["ee_velocity"])] = np.asarray(ee_velocity, dtype=np.float64)
            state[slice(*schema["joint_position"])] = np.asarray(joint_position, dtype=np.float64)
            state[slice(*schema["goal_position"])] = goal
            state[slice(*schema["goal_relative"])] = goal - mapped_current
            state[slice(*schema["objects_relative"])] = object_rows.reshape(-1)
            state[slice(*schema["object_mask"])] = object_mask
            raw_states.append(state)
        q_costs, diagnostics = backend.evaluate(np.asarray(raw_states), actions)
        deviation = np.linalg.norm(actions - human[None, :], axis=1) / max(self.action_step_m, 1e-9)
        expected = np.dot(np.asarray(probs, dtype=np.float64), q_costs)
        expected += self.qmdp_cost_user_deviation_weight * deviation
        selected = int(np.argmin(expected))
        best_action = actions[selected]
        blended, guard = self._blend_with_human_guard(human, best_action)
        return blended, {
            "selected_action_index": selected,
            "selected_robot_action_xyz": best_action.tolist(),
            "human_action_xyz": human.tolist(),
            "expected_cost": float(expected[selected]),
            "inference": diagnostics,
            **guard,
        }

    def _qmdp_action(self, current, scored, probs, joystick):
        human = self._human_action(joystick)
        best_action = np.zeros(3, dtype=np.float64)
        best_cost = None
        best_debug = []
        for action in self._candidate_actions(current, scored, joystick):
            expected_cost = 0.0
            goal_costs = []
            for item, prob in zip(scored, probs):
                cost = self._goal_cost_to_go(current, action, item["candidate"], human)
                weighted = float(prob) * float(cost)
                expected_cost += weighted
                goal_costs.append(
                    {
                        "candidate_id": str(item["candidate"]["candidate_id"]),
                        "belief": float(prob),
                        "cost_to_go": float(cost),
                        "weighted_cost": float(weighted),
                    }
                )
            if best_cost is None or expected_cost < best_cost:
                best_cost = float(expected_cost)
                best_action = np.asarray(action, dtype=np.float64)
                best_debug = goal_costs
        blended, guard = self._blend_with_human_guard(human, best_action)
        return blended, {
            "expected_cost": float(best_cost if best_cost is not None else 0.0),
            "selected_robot_action_xyz": [float(v) for v in best_action],
            "human_action_xyz": [float(v) for v in human],
            "goal_conditioned_costs": best_debug,
            **guard,
        }

    def _tick(self, _event):
        start = rospy.Time.now().to_sec()
        with self.lock:
            if self.latest_ee is None:
                self.status_pub.publish(String("waiting reason=no_ee"))
                return
            candidates = self._allowed_candidates_locked()
            if not candidates:
                self.status_pub.publish(String("waiting reason=no_allowed_candidates"))
                return
            current = np.array(
                [
                    float(self.latest_ee.position.x),
                    float(self.latest_ee.position.y),
                    float(self.latest_ee.position.z),
                ],
                dtype=np.float64,
            )
            joystick = self._joystick_xy_locked()
            context = dict(self.current_context)
            current_phase = self.current_phase
            trial_key = self.current_trial_key
            top_goal_id = self._candidate_id_for_label(self.top_goal_label)
            ee_velocity = self.latest_ee_velocity.copy()
            joint_position = (None if self.latest_joint_position is None
                              else self.latest_joint_position.copy())
            joint_age = (float("inf") if self.latest_joint_time is None else
                         max(0.0, (rospy.Time.now() - self.latest_joint_time).to_sec()))

        cost_backend = "grid_dijkstra" if self._ensure_value_maps(candidates, current) else "euclidean"
        scored = self._score_candidates(current, candidates, joystick)
        labels = [str(item["candidate"]["candidate_id"]) for item in scored]
        if joystick is None:
            observation_likelihood = np.ones(len(scored), dtype=np.float64) / float(len(scored))
            with self.lock:
                probs = self._belief_vector_locked(labels)
            observation_mode = "belief_hold_no_user_input"
        else:
            observation_likelihood = self._softmax([item["score"] for item in scored])
            with self.lock:
                probs = self._belief_update_locked(labels, observation_likelihood)
            observation_mode = "joystick_maxent"

        top_idx = int(np.argmax(probs))
        top = scored[top_idx]
        intent_id = str(top["candidate"]["candidate_id"])
        confidence = float(probs[top_idx])
        sorted_probs = sorted([float(v) for v in probs], reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        confident = confidence >= self.confidence_threshold
        analytical_action, analytical_debug = self._qmdp_action(current, scored, probs, joystick)
        task_type = str(context.get("active_step_id") or current_phase or "")
        action = analytical_action
        qmdp_debug = analytical_debug
        backend_debug = {
            "requested_backend": self.qmdp_q_backend,
            "executed_backend": "analytical",
            "shadow_mode": bool(self.learned_q_shadow_mode),
            "fallback_reason": "",
            "skipped_reason": "",
            "task_type": task_type,
            "joint_state_age_sec": None if not math.isfinite(joint_age) else float(joint_age),
            "joint_position": (joint_position.tolist() if joint_position is not None else []),
        }
        learned_requested = self.qmdp_q_backend == "learned" or self.learned_q_shadow_mode
        learned_phase_enabled = task_type in self.learned_q_phases
        if learned_requested and not learned_phase_enabled:
            backend_debug["skipped_reason"] = "phase_not_enabled:{}".format(task_type or "<empty>")
        if learned_requested and learned_phase_enabled:
            try:
                if joint_age > self.joint_state_max_age_sec:
                    raise RuntimeError("joint_state_stale:{:.3f}s".format(joint_age))
                learned_action, learned_debug = self._learned_q_action(
                    current, scored, probs, joystick, joint_position, ee_velocity)
                denom = _norm(analytical_action) * _norm(learned_action)
                comparison_angle = 0.0 if denom < 1e-12 else math.degrees(math.acos(float(
                    np.clip(np.dot(analytical_action, learned_action) / denom, -1.0, 1.0))))
                backend_debug.update({
                    "learned_action_xyz": learned_action.tolist(),
                    "analytical_action_xyz": analytical_action.tolist(),
                    "learned_vs_analytical_angle_deg": float(comparison_angle),
                    "learned_q": learned_debug,
                })
                if self.qmdp_q_backend == "learned" and not self.learned_q_shadow_mode:
                    action = learned_action
                    qmdp_debug = learned_debug
                    backend_debug["executed_backend"] = "learned"
            except Exception as exc:
                backend_debug["fallback_reason"] = "{}: {}".format(type(exc).__name__, exc)
        qmdp_debug["backend"] = backend_debug
        qmdp_debug["cost_backend"] = cost_backend
        if self.value_grid_meta:
            qmdp_debug["value_grid"] = dict(self.value_grid_meta)
        latency = max(0.0, rospy.Time.now().to_sec() - start)
        agrees = bool(intent_id and top_goal_id and intent_id == top_goal_id)

        dist_msg = Float32MultiArray()
        dist_msg.layout.dim.append(MultiArrayDimension(label="objects", size=len(labels), stride=len(labels)))
        dist_msg.data = [float(v) for v in probs]
        labels_msg = Int32MultiArray()
        labels_msg.data = [int(label) for label in labels if label.lstrip("-").isdigit()]
        action_msg = Float32MultiArray()
        action_msg.layout.dim.append(MultiArrayDimension(label="xyz", size=3, stride=3))
        action_msg.data = [float(v) for v in action]

        candidate_debug = []
        for item, prob, obs_prob in zip(scored, probs, observation_likelihood):
            candidate = item["candidate"]
            candidate_debug.append(
                {
                    "candidate_id": str(candidate["candidate_id"]),
                    "object_name": str(candidate.get("object_name") or ""),
                    "category": str(candidate.get("category") or ""),
                    "probability": float(prob),
                    "observation_likelihood": float(obs_prob),
                    "posterior_belief": float(prob),
                    "score": float(item["score"]),
                    "current_distance_m": float(item["current_distance_m"]),
                    "next_user_distance_m": float(item["next_user_distance_m"]),
                    "current_cost_to_go": float(item["current_cost_to_go"]),
                    "next_user_cost_to_go": float(item["next_user_cost_to_go"]),
                    "user_progress_m": float(item["user_progress_m"]),
                    "cost_progress": float(item["cost_progress"]),
                    "joystick_alignment": float(item["joystick_alignment"]),
                }
            )

        result = {
            "timestamp": datetime.now().isoformat(),
            "trial_key": trial_key,
            "task_type": task_type,
            "method": "pomdp",
            "predicted_candidate_id": intent_id,
            "model_confidence": confidence,
            "confidence_margin": float(margin),
            "confident": bool(confident),
            "observation_mode": observation_mode,
            "top_goal_candidate_id": top_goal_id,
            "agrees_with_online": bool(agrees),
            "assisted_action_xyz": [float(v) for v in action],
            "qmdp_assistance": qmdp_debug,
            "latency_sec_total": latency,
            "latency_sec_wall": latency,
            "user_input_observation": {
                "used_for_belief_update": bool(joystick is not None),
                "xy_direction": [float(v) for v in joystick[0]] if joystick is not None else [],
                "magnitude": float(joystick[1]) if joystick is not None else 0.0,
                "projection_step_m": float(self.user_action_step_m),
            },
            "candidates": candidate_debug,
        }
        with self.lock:
            result["intent_switched"] = bool(self.last_prediction_id and self.last_prediction_id != intent_id)
            self.last_prediction_id = intent_id
            if self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.write(json.dumps(result, sort_keys=True) + "\n")
                self.log_handle.flush()

        prediction_msg = String(json.dumps(result, sort_keys=True))
        self.prediction_pub.publish(prediction_msg)
        self.predicted_intent_pub.publish(String(intent_id))
        self.confidence_pub.publish(Float32(confidence))
        self.assisted_action_pub.publish(action_msg)
        self.distribution_pub.publish(dist_msg)
        self.distribution_labels_pub.publish(labels_msg)
        self.agreement_pub.publish(Bool(agrees))
        self.status_pub.publish(
            String(
                "ok method=pomdp confident={} intent={} prob={:.2f} margin={:.2f} mode={} latency={:.3f}".format(
                    confident, intent_id, confidence, margin, observation_mode, latency
                )
            )
        )

    def _shutdown(self):
        with self.lock:
            if self.log_handle is not None:
                try:
                    self.log_handle.flush()
                    self.log_handle.close()
                except Exception:
                    pass


if __name__ == "__main__":
    POMDPOnlineNode()
    rospy.spin()
