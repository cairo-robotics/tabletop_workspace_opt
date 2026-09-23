#!/usr/bin/env python3
"""POMDP shared-autonomy baseline following hindsight optimization.

This node intentionally implements the core algorithm only:

1. Maintain a belief over candidate goals.
2. Update that belief from discrete joystick action evidence with a goal-conditioned
   MaxEnt policy normalized over possible user actions.
3. Select assistance by minimizing expected goal-conditioned cost-to-go.

Task confirmation, takeover policy, and experiment logging live outside this
node.  No special-case gates or task-specific intent modes are applied here.
"""

import json
import math
import os
import threading
import heapq
from datetime import datetime

import numpy as np
import rospy
import yaml
from intera_core_msgs.msg import EndpointState
from sensor_msgs.msg import Joy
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
        self.confidence_threshold = float(rospy.get_param("~confidence_threshold", 0.48))
        self.confidence_margin_threshold = max(
            0.0,
            float(rospy.get_param("~confidence_margin_threshold", 0.20)),
        )
        self.temperature = max(1e-6, float(rospy.get_param("~temperature", 1.0)))
        self.belief_stickiness = max(0.0, min(1.0, float(rospy.get_param("~belief_stickiness", 1.0))))
        self.likelihood_floor = max(0.0, float(rospy.get_param("~likelihood_floor", 1e-4)))

        self.distance_weight = float(rospy.get_param("~distance_weight", 2.0))
        self.progress_weight = float(rospy.get_param("~progress_weight", 14.0))
        self.joystick_alignment_weight = float(rospy.get_param("~joystick_alignment_weight", 2.0))
        self.user_action_step_m = float(rospy.get_param("~user_action_step_m", 0.025))
        self.observation_rationality = max(
            0.0,
            float(rospy.get_param("~observation_rationality", 28.0)),
        )
        self.observation_action_directions = max(
            4,
            int(rospy.get_param("~observation_action_directions", 16)),
        )
        self.observation_lapse_probability = max(
            0.0,
            min(1.0, float(rospy.get_param("~observation_lapse_probability", 0.05))),
        )
        self.evidence_action_interval_sec = max(
            0.02,
            float(rospy.get_param("~evidence_action_interval_sec", 0.20)),
        )
        self.evidence_min_direction_change_rad = math.radians(
            max(0.0, float(rospy.get_param("~evidence_min_direction_change_deg", 20.0)))
        )
        self.joystick_max_age_sec = max(
            0.0,
            float(rospy.get_param("~joystick_max_age_sec", 0.50)),
        )
        self.confirm_button_index = int(rospy.get_param("~confirm_button_index", 2))

        self.action_step_m = float(rospy.get_param("~action_step_m", 0.025))
        self.qmdp_cost_distance_weight = float(rospy.get_param("~qmdp_cost_distance_weight", 1.0))
        self.qmdp_cost_effort_weight = float(rospy.get_param("~qmdp_cost_effort_weight", 0.05))
        self.qmdp_cost_user_deviation_weight = float(rospy.get_param("~qmdp_cost_user_deviation_weight", 0.25))
        self.qmdp_cost_z_weight = float(rospy.get_param("~qmdp_cost_z_weight", 0.0))
        self.qmdp_action_directions = max(4, int(rospy.get_param("~qmdp_action_directions", 8)))
        self.qmdp_include_goal_directions = _parse_bool(rospy.get_param("~qmdp_include_goal_directions", True))
        self.qmdp_use_z_action = _parse_bool(rospy.get_param("~qmdp_use_z_action", False))
        self.qmdp_assist_phases = {
            item.strip().lower()
            for item in str(
                rospy.get_param(
                    "~qmdp_assist_phases",
                    "select_sandwich_item,place_sandwich_item,sandwich_item,sandwich_place,"
                    "select_sort_object,select_sort_destination,sort_destination,"
                    "select_breakfast_ingredient,select_breakfast_milk,"
                    "select_lego_brick,select_lego_destination",
                )
            ).replace(",", " ").split()
            if item.strip()
        }
        self.use_grid_cost_to_go = _parse_bool(rospy.get_param("~use_grid_cost_to_go", True))
        self.grid_resolution_m = max(0.005, float(rospy.get_param("~grid_resolution_m", 0.015)))
        self.grid_workspace_margin_m = max(0.02, float(rospy.get_param("~grid_workspace_margin_m", 0.15)))
        self.grid_obstacle_inflation_m = max(0.0, float(rospy.get_param("~grid_obstacle_inflation_m", 0.025)))
        # Candidate masks identify goals. They are not planar obstacles because the
        # end effector travels above tabletop objects during the intent phase.
        self.grid_obstacle_cost = max(0.0, float(rospy.get_param("~grid_obstacle_cost", 0.0)))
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
                    "trial_start,context_changed,confirm_cancel",
                )
            ).replace(",", " ").split()
            if item.strip()
        )

        self.label_to_meta, self.tag_id_to_meta = self._load_object_map()
        self.manual_label_map = self._load_manual_label_map()
        self.manual_label_signature = self._manual_label_signature(self.manual_label_map)
        self._load_user_model()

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
        self.latest_axes = []
        self.latest_buttons = []
        self.latest_joy_time_sec = None
        self.candidates = []
        self.allowed_tag_ids = set()
        self.current_context = {}
        self.current_phase = ""
        self.current_trial_key = ""
        self.top_goal_label = ""
        self.last_prediction_id = ""
        self.belief = {}
        self.last_evidence_pose_xy = None
        self.last_evidence_direction = None
        self.last_evidence_time_sec = None
        self.action_evidence_count = 0
        self.inference_frozen = False
        self.value_map_key = None
        self.value_maps = {}
        self.value_grid_meta = {}

        self.prediction_pub = rospy.Publisher(self.output_namespace + "/prediction", String, queue_size=10)
        self.predicted_intent_pub = rospy.Publisher(self.output_namespace + "/predicted_intent", String, queue_size=10)
        self.confidence_pub = rospy.Publisher(self.output_namespace + "/confidence", Float32, queue_size=10)
        self.assisted_action_pub = rospy.Publisher(self.output_namespace + "/assisted_action_xyz", Float32MultiArray, queue_size=10)
        self.assist_active_pub = rospy.Publisher(self.output_namespace + "/assist_active", Bool, queue_size=10)
        self.distribution_pub = rospy.Publisher(self.output_namespace + "/distribution", Float32MultiArray, queue_size=10)
        self.distribution_labels_pub = rospy.Publisher(self.output_namespace + "/distribution_labels", Int32MultiArray, queue_size=10)
        self.agreement_pub = rospy.Publisher(self.output_namespace + "/agrees_with_online", Bool, queue_size=10)
        self.status_pub = rospy.Publisher(self.output_namespace + "/status", String, queue_size=10)

        rospy.Subscriber(self.end_effector_topic, EndpointState, self._ee_cb, queue_size=50)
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
            ("observation_rationality", "observation_rationality"),
            ("observation_lapse_probability", "observation_lapse_probability"),
        ):
            if key not in weights:
                continue
            try:
                value = float(weights[key])
            except Exception:
                continue
            if attr == "temperature":
                value = max(1e-6, value)
            elif attr == "observation_rationality":
                value = max(0.0, value)
            elif attr == "observation_lapse_probability":
                value = max(0.0, min(1.0, value))
            setattr(self, attr, value)

    def _reset_belief_locked(self):
        self.last_prediction_id = ""
        self.belief = {}
        self.last_evidence_pose_xy = None
        self.last_evidence_direction = None
        self.last_evidence_time_sec = None
        self.action_evidence_count = 0
        self.inference_frozen = False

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

    def _joy_cb(self, msg):
        with self.lock:
            previous_buttons = self.latest_buttons
            self.latest_axes = list(msg.axes)
            self.latest_buttons = list(msg.buttons)
            self.latest_joy_time_sec = rospy.Time.now().to_sec()
            idx = self.confirm_button_index
            pressed = idx >= 0 and idx < len(self.latest_buttons) and bool(self.latest_buttons[idx])
            was_pressed = idx >= 0 and idx < len(previous_buttons) and bool(previous_buttons[idx])
            if pressed and not was_pressed:
                self.inference_frozen = True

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
        with self.lock:
            if name in self.reset_events:
                self._reset_belief_locked()
            elif (
                name == "auto_start"
                or (name == "confirm_accept" and str(payload.get("stage") or "").strip().lower() == "selection")
            ):
                self.inference_frozen = True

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

    def _joystick_xy_locked(self, now_sec):
        axes = self.latest_axes
        if not axes:
            return None
        if self.latest_joy_time_sec is None:
            return None
        if self.joystick_max_age_sec > 0.0:
            age = max(0.0, float(now_sec) - float(self.latest_joy_time_sec))
            if age > self.joystick_max_age_sec:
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

    def _allowed_candidates_locked(self):
        return [item for item in self.candidates if self._candidate_allowed(item["candidate_id"])]

    def _consume_action_evidence_locked(self, current, joystick, now_sec):
        debug = {
            "used": False,
            "reason": "no_user_input",
            "translation_since_update_m": 0.0,
            "direction_change_deg": 0.0,
            "elapsed_since_update_sec": 0.0,
            "count": int(self.action_evidence_count),
        }
        if joystick is None:
            return False, debug

        current_xy = np.asarray(current[:2], dtype=np.float64)
        direction = np.asarray(joystick[0], dtype=np.float64)
        if self.last_evidence_pose_xy is None or self.last_evidence_direction is None:
            reason = "first_action"
            should_update = True
        else:
            translation = _norm(current_xy - self.last_evidence_pose_xy)
            dot = max(-1.0, min(1.0, float(np.dot(direction, self.last_evidence_direction))))
            direction_change = math.acos(dot)
            previous_time = now_sec if self.last_evidence_time_sec is None else self.last_evidence_time_sec
            elapsed = max(0.0, float(now_sec) - float(previous_time))
            debug.update(
                {
                    "translation_since_update_m": float(translation),
                    "direction_change_deg": float(math.degrees(direction_change)),
                    "elapsed_since_update_sec": float(elapsed),
                }
            )
            if direction_change >= self.evidence_min_direction_change_rad:
                reason = "direction_change"
                should_update = True
            elif elapsed + 1e-6 >= self.evidence_action_interval_sec:
                reason = "fixed_action_step"
                should_update = True
            else:
                reason = "insufficient_new_action"
                should_update = False

        debug["reason"] = reason
        if should_update:
            self.last_evidence_pose_xy = current_xy.copy()
            self.last_evidence_direction = direction.copy()
            self.last_evidence_time_sec = float(now_sec)
            self.action_evidence_count += 1
            debug["used"] = True
            debug["count"] = int(self.action_evidence_count)
        return should_update, debug

    def _observation_actions(self, joystick):
        magnitude = float(joystick[1])
        step = float(self.user_action_step_m) * magnitude
        observed = np.asarray(joystick[0], dtype=np.float64) * step
        actions = [observed]
        for idx in range(self.observation_action_directions):
            angle = 2.0 * math.pi * float(idx) / float(self.observation_action_directions)
            action = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64) * step
            if not any(_norm(action - existing) < 1e-6 for existing in actions):
                actions.append(action)
        return actions

    def _goal_action_advantage(self, current, candidate, action_xy):
        current_cost = self._candidate_cost_to_go(candidate, current[:2])
        next_xy = np.asarray(current[:2], dtype=np.float64) + np.asarray(action_xy, dtype=np.float64)
        next_cost = self._candidate_cost_to_go(candidate, next_xy)
        action_cost = _norm(action_xy)
        advantage = float(current_cost - (action_cost + next_cost))
        return advantage, float(current_cost), float(next_cost), float(action_cost)

    def _score_candidates(self, current, candidates, joystick):
        joy_unit = joystick[0] if joystick is not None else None
        joy_mag = joystick[1] if joystick is not None else 0.0
        user_step_xy = np.zeros(2, dtype=np.float64)
        if joy_unit is not None:
            user_step_xy = np.asarray(joy_unit, dtype=np.float64) * self.user_action_step_m * joy_mag
        next_user = np.asarray(current, dtype=np.float64).copy()
        next_user[:2] += user_step_xy

        observation_actions = self._observation_actions(joystick) if joystick is not None else []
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
            observed_advantage = 0.0
            observed_action_probability = 1.0 / float(max(1, len(candidates)))
            best_action_advantage = 0.0
            action_advantages = []
            if observation_actions:
                advantages = [
                    self._goal_action_advantage(current, candidate, action)[0]
                    for action in observation_actions
                ]
                action_advantages = [float(value) for value in advantages]
                utilities = np.asarray(advantages, dtype=np.float64)
                utilities *= float(self.observation_rationality) / float(self.temperature)
                utilities -= float(np.max(utilities))
                action_probs = np.exp(utilities)
                action_probs /= max(float(np.sum(action_probs)), 1e-12)
                random_prob = 1.0 / float(len(observation_actions))
                observed_action_probability = (
                    (1.0 - self.observation_lapse_probability) * float(action_probs[0])
                    + self.observation_lapse_probability * random_prob
                )
                observed_advantage = float(advantages[0])
                best_action_advantage = float(max(advantages))
            score = math.log(max(observed_action_probability, self.likelihood_floor))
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
                    "goal_conditioned_advantage": float(observed_advantage),
                    "best_action_advantage": float(best_action_advantage),
                    "observed_action_probability": float(observed_action_probability),
                    "action_advantages": action_advantages,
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
        action_magnitude = self.action_step_m
        if joystick is not None:
            action_magnitude *= float(joystick[1])
        if _norm(human[:2]) > 1e-9:
            actions.append(human)
        for idx in range(self.qmdp_action_directions):
            angle = 2.0 * math.pi * float(idx) / float(self.qmdp_action_directions)
            actions.append(
                np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64)
                * action_magnitude
            )
        if self.qmdp_include_goal_directions:
            for item in scored:
                to_goal = np.asarray(item["candidate"]["xyz"] - current, dtype=np.float64)
                if not self.qmdp_use_z_action:
                    to_goal[2] = 0.0
                unit = _unit(to_goal)
                if unit is not None:
                    actions.append(unit * action_magnitude)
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
            if self.grid_obstacle_cost > 0.0:
                for obstacle in footprints:
                    if str(obstacle["candidate_id"]) == goal_id:
                        continue
                    oxy = obstacle["xy"]
                    radius = float(obstacle["radius_m"]) + self.grid_obstacle_inflation_m
                    dist = np.sqrt((xx - float(oxy[0])) ** 2 + (yy - float(oxy[1])) ** 2)
                    cell_cost[dist <= radius] += self.grid_obstacle_cost
            maps[goal_id] = self._dijkstra_value_map(
                goal["xy"],
                float(goal["radius_m"]),
                cell_cost,
                min_x,
                min_y,
                res,
            )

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

    def _dijkstra_value_map(self, goal_xy, goal_radius_m, cell_cost, min_x, min_y, res):
        ny, nx = cell_cost.shape
        values = np.full((ny, nx), np.inf, dtype=np.float64)
        center = self._grid_index(goal_xy, min_x, min_y, res, nx, ny)
        if center is None:
            return values

        radius = max(0.0, float(goal_radius_m))
        radius_cells = int(math.ceil(radius / max(float(res), 1e-9)))
        cx, cy = center
        starts = []
        for iy in range(max(0, cy - radius_cells), min(ny, cy + radius_cells + 1)):
            y = float(min_y) + float(iy) * float(res)
            for ix in range(max(0, cx - radius_cells), min(nx, cx + radius_cells + 1)):
                x = float(min_x) + float(ix) * float(res)
                if math.hypot(x - float(goal_xy[0]), y - float(goal_xy[1])) <= radius + 1e-9:
                    values[iy, ix] = 0.0
                    starts.append((0.0, ix, iy))
        if not starts:
            values[cy, cx] = 0.0
            starts.append((0.0, cx, cy))
        heap = list(starts)
        heapq.heapify(heap)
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

    def _grid_cost_to_go(self, candidate_id, next_xy, goal_xy, goal_radius_m):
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
            center_distance = _norm(
                np.asarray(goal_xy, dtype=np.float64) - np.asarray(next_xy, dtype=np.float64)
            )
            return max(0.0, center_distance - float(goal_radius_m)) + self.grid_workspace_margin_m
        ix, iy = idx
        value = float(values[iy, ix])
        if not math.isfinite(value):
            return _norm(np.asarray(goal_xy, dtype=np.float64) - np.asarray(next_xy, dtype=np.float64)) + self.grid_obstacle_cost
        return value

    def _candidate_cost_to_go(self, candidate, xy):
        footprint = self._candidate_footprint(candidate)
        if footprint is None:
            goal_xy = np.asarray(candidate["xyz"][:2], dtype=np.float64)
            goal_radius_m = 0.0
        else:
            goal_xy = np.asarray(footprint["xy"], dtype=np.float64)
            goal_radius_m = float(footprint["radius_m"])
        grid_cost = self._grid_cost_to_go(
            str(candidate["candidate_id"]),
            xy,
            goal_xy,
            goal_radius_m,
        )
        if grid_cost is not None:
            return float(grid_cost)
        return max(
            0.0,
            _norm(goal_xy - np.asarray(xy, dtype=np.float64)) - goal_radius_m,
        )

    def _goal_cost_to_go(self, current, action, candidate, human):
        next_state = np.asarray(current, dtype=np.float64) + np.asarray(action, dtype=np.float64)
        goal = np.asarray(candidate["xyz"], dtype=np.float64)
        step = max(self.action_step_m, 1e-9)
        # Express every term in nominal action steps. Without this normalization,
        # meter-valued path cost is dominated by dimensionless effort penalties.
        xy_cost = self._candidate_cost_to_go(candidate, next_state[:2]) / step
        z_distance = (
            abs(float(goal[2] - next_state[2])) / step
            if self.qmdp_cost_z_weight > 0.0
            else 0.0
        )
        effort = _norm(action) / step
        user_deviation = _norm(np.asarray(action, dtype=np.float64) - human) / step
        return (
            self.qmdp_cost_distance_weight * xy_cost
            + self.qmdp_cost_z_weight * z_distance
            + self.qmdp_cost_effort_weight * effort
            + self.qmdp_cost_user_deviation_weight * user_deviation
        )

    def _qmdp_action(self, current, scored, probs, joystick):
        human = self._human_action(joystick)
        best_action = np.zeros(3, dtype=np.float64)
        best_cost = None
        best_debug = []
        action_debug = []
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
            action_debug.append(
                {
                    "action_xyz": [float(v) for v in action],
                    "expected_cost": float(expected_cost),
                }
            )
            if best_cost is None or expected_cost < best_cost:
                best_cost = float(expected_cost)
                best_action = np.asarray(action, dtype=np.float64)
                best_debug = goal_costs
        # The deviation term above already encodes the control-authority tradeoff.
        # Return the selected QMDP action directly so downstream control does not
        # count the human command a second time.
        return best_action, {
            "expected_cost": float(best_cost if best_cost is not None else 0.0),
            "selected_robot_action_xyz": [float(v) for v in best_action],
            "human_action_xyz": [float(v) for v in human],
            "goal_conditioned_costs": best_debug,
            "candidate_action_costs": action_debug,
            "action_semantics": "selected_qmdp_planar_action",
        }

    def _tick(self, _event):
        start = rospy.Time.now().to_sec()
        with self.lock:
            if self.latest_ee is None:
                self.assist_active_pub.publish(Bool(False))
                self.status_pub.publish(String("waiting reason=no_ee"))
                return
            candidates = self._allowed_candidates_locked()
            if not candidates:
                self.assist_active_pub.publish(Bool(False))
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
            joystick = self._joystick_xy_locked(start)
            inference_frozen = bool(self.inference_frozen)
            if inference_frozen:
                use_action_evidence = False
                evidence_debug = {
                    "used": False,
                    "reason": "decision_committed",
                    "translation_since_update_m": 0.0,
                    "direction_change_deg": 0.0,
                    "elapsed_since_update_sec": 0.0,
                    "count": int(self.action_evidence_count),
                }
            else:
                use_action_evidence, evidence_debug = self._consume_action_evidence_locked(
                    current,
                    joystick,
                    start,
                )
            context = dict(self.current_context)
            trial_key = self.current_trial_key
            top_goal_id = self._candidate_id_for_label(self.top_goal_label)

        task_type = str(context.get("active_step_id") or self.current_phase or "")
        assist_active = (
            task_type.strip().lower() in self.qmdp_assist_phases
            and not inference_frozen
            and joystick is not None
        )

        cost_backend = "grid_dijkstra" if self._ensure_value_maps(candidates, current) else "euclidean"
        scored = self._score_candidates(current, candidates, joystick)
        labels = [str(item["candidate"]["candidate_id"]) for item in scored]
        if inference_frozen:
            observation_likelihood = np.asarray(
                [item["observed_action_probability"] for item in scored],
                dtype=np.float64,
            )
            observation_likelihood /= max(float(np.sum(observation_likelihood)), 1e-12)
            with self.lock:
                probs = self._belief_vector_locked(labels)
            observation_mode = "belief_hold_decision_committed"
        elif joystick is None:
            observation_likelihood = np.ones(len(scored), dtype=np.float64) / float(len(scored))
            with self.lock:
                probs = self._belief_vector_locked(labels)
            observation_mode = "belief_hold_no_user_input"
        elif not use_action_evidence:
            observation_likelihood = np.asarray(
                [item["observed_action_probability"] for item in scored],
                dtype=np.float64,
            )
            observation_likelihood /= max(float(np.sum(observation_likelihood)), 1e-12)
            with self.lock:
                probs = self._belief_vector_locked(labels)
            observation_mode = "belief_hold_no_new_action"
        else:
            observation_likelihood = np.asarray(
                [item["observed_action_probability"] for item in scored],
                dtype=np.float64,
            )
            observation_likelihood /= max(float(np.sum(observation_likelihood)), 1e-12)
            with self.lock:
                probs = self._belief_update_locked(labels, observation_likelihood)
            observation_mode = "maxent_cost_to_go_update"

        top_idx = int(np.argmax(probs))
        top = scored[top_idx]
        intent_id = str(top["candidate"]["candidate_id"])
        confidence = float(probs[top_idx])
        sorted_probs = sorted([float(v) for v in probs], reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        confident = (
            confidence >= self.confidence_threshold
            and margin >= self.confidence_margin_threshold
        )
        action, qmdp_debug = self._qmdp_action(current, scored, probs, joystick)
        if not assist_active:
            action = np.zeros(3, dtype=np.float64)
        qmdp_debug["active"] = bool(assist_active)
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
                    "goal_conditioned_advantage": float(item["goal_conditioned_advantage"]),
                    "best_action_advantage": float(item["best_action_advantage"]),
                    "observed_action_probability": float(item["observed_action_probability"]),
                    "action_advantages": list(item["action_advantages"]),
                }
            )

        result = {
            "timestamp": datetime.now().isoformat(),
            "trial_key": trial_key,
            "task_type": task_type,
            "method": "pomdp",
            "algorithm_version": "pomdp_maxent_goal_region_qmdp_v4",
            "observation_model": "goal_region_maxent_fixed_step_action_policy",
            "model_parameters": {
                "rationality": float(self.observation_rationality),
                "temperature": float(self.temperature),
                "lapse_probability": float(self.observation_lapse_probability),
                "belief_stickiness": float(self.belief_stickiness),
                "qmdp_distance_weight": float(self.qmdp_cost_distance_weight),
                "qmdp_effort_weight": float(self.qmdp_cost_effort_weight),
                "qmdp_user_deviation_weight": float(self.qmdp_cost_user_deviation_weight),
                "qmdp_z_weight": float(self.qmdp_cost_z_weight),
                "qmdp_cost_units": "nominal_action_steps",
            },
            "robot_state_xyz": [float(v) for v in current],
            "predicted_candidate_id": intent_id,
            "model_confidence": confidence,
            "confidence_margin": float(margin),
            "confidence_threshold": float(self.confidence_threshold),
            "confidence_margin_threshold": float(self.confidence_margin_threshold),
            "confident": bool(confident),
            "inference_frozen": bool(inference_frozen),
            "observation_mode": observation_mode,
            "top_goal_candidate_id": top_goal_id,
            "agrees_with_online": bool(agrees),
            "assisted_action_xyz": [float(v) for v in action],
            "qmdp_assistance": qmdp_debug,
            "latency_sec_total": latency,
            "latency_sec_wall": latency,
            "user_input_observation": {
                "used_for_belief_update": bool(use_action_evidence),
                "xy_direction": [float(v) for v in joystick[0]] if joystick is not None else [],
                "magnitude": float(joystick[1]) if joystick is not None else 0.0,
                "projection_step_m": float(self.user_action_step_m),
                "evidence": evidence_debug,
                "action_directions": int(self.observation_action_directions),
                "rationality": float(self.observation_rationality),
                "lapse_probability": float(self.observation_lapse_probability),
                "action_interval_sec": float(self.evidence_action_interval_sec),
                "joystick_age_sec": (
                    None
                    if self.latest_joy_time_sec is None
                    else max(0.0, float(start) - float(self.latest_joy_time_sec))
                ),
            },
            "candidates": candidate_debug,
        }
        with self.lock:
            result["intent_switched"] = bool(self.last_prediction_id and self.last_prediction_id != intent_id)
            self.last_prediction_id = intent_id
            if self.log_handle is not None:
                self.log_handle.write(json.dumps(result, sort_keys=True) + "\n")
                self.log_handle.flush()

        prediction_msg = String(json.dumps(result, sort_keys=True))
        self.prediction_pub.publish(prediction_msg)
        self.predicted_intent_pub.publish(String(intent_id))
        self.confidence_pub.publish(Float32(confidence))
        self.assisted_action_pub.publish(action_msg)
        self.assist_active_pub.publish(Bool(assist_active))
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
        if self.log_handle is not None:
            try:
                self.log_handle.flush()
                self.log_handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    POMDPOnlineNode()
    rospy.spin()
