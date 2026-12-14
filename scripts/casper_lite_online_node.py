#!/usr/bin/env python3
"""Observe-only online CASPER-lite VLM intent predictor.

This node mirrors the CASPER Section 3.2 pattern at runtime: collect a short
teleoperation observation history, render lightweight visual prompts, run a VLM
in a background thread, and publish the inferred intent. It does not command the
robot or modify the existing intent distribution.
"""

import json
import math
import os
import signal
import subprocess
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import cv2
import numpy as np
import rospy
import yaml
from cv_bridge import CvBridge
from intera_core_msgs.msg import EndpointState
from sensor_msgs.msg import Image, Joy
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32MultiArray, String
from vision_msgs.msg import Detection2DArray

from casper_lite_evaluator import build_prompt, parse_model_response
from render_casper_visual_prompts import render_row, render_semantic_map


def _parse_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class CasperLiteOnlineNode(object):
    def __init__(self):
        rospy.init_node("casper_lite_online_node")

        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        default_frame_dir = os.path.join(package_root, "logs", "casper_online_frames")
        self.image_topic = str(rospy.get_param("~image_topic", "/camera/color/image_raw")).strip()
        self.end_effector_topic = str(
            rospy.get_param("~end_effector_topic", "/robot/limb/right/endpoint_state")
        ).strip()
        self.joy_topic = str(rospy.get_param("~joy_topic", "joy")).strip()
        self.joystick_direction_threshold = float(rospy.get_param("~joystick_direction_threshold", 0.10))
        self.joystick_direction_x_axis = int(rospy.get_param("~joystick_direction_x_axis", 1))
        self.joystick_direction_y_axis = int(rospy.get_param("~joystick_direction_y_axis", 0))
        self.joystick_direction_x_sign = float(rospy.get_param("~joystick_direction_x_sign", 1.0))
        self.joystick_direction_y_sign = float(rospy.get_param("~joystick_direction_y_sign", 1.0))
        self.candidates_topic = str(rospy.get_param("~candidates_topic", "/hybrid_grasp_registry/detections")).strip()
        self.allowed_ids_topic = str(rospy.get_param("~allowed_ids_topic", "/task_context/allowed_tag_ids")).strip()
        self.trial_context_topic = str(rospy.get_param("~trial_context_topic", "/user_study/trial_context")).strip()
        self.study_event_topic = str(rospy.get_param("~study_event_topic", "/user_study/events")).strip()
        self.execution_state_topic = str(
            rospy.get_param("~execution_state_topic", "/intent_inference/execution_state")
        ).strip()
        self.top_goal_topic = str(rospy.get_param("~top_goal_topic", "/apriltag_intent_inference/top_goal")).strip()
        self.top_probability_topic = str(
            rospy.get_param("~top_probability_topic", "/apriltag_intent_inference/top_probability")
        ).strip()
        self.distribution_topic = str(rospy.get_param("~distribution_topic", "/apriltag_intent_inference/distribution")).strip()
        self.selected_grasp_label_topic = str(
            rospy.get_param("~selected_grasp_label_topic", "/shared_autonomy/selected_grasp_label")
        ).strip()
        self.manual_label_state_topic = str(rospy.get_param("~manual_label_state_topic", "/sam_manual_labeler/state")).strip()
        self.object_map_yaml = os.path.expanduser(
            rospy.get_param("~object_map_yaml", os.path.join(package_root, "config", "apriltag_object_map.yaml"))
        )
        self.frame_dir = os.path.expanduser(rospy.get_param("~frame_dir", default_frame_dir))
        default_log_dir = os.path.dirname(self.frame_dir)
        self.log_dir = os.path.expanduser(rospy.get_param("~log_dir", default_log_dir))
        self.log_predictions = _parse_bool(rospy.get_param("~log_predictions", True))
        self.predict_command = str(
            rospy.get_param(
                "~predict_command",
                "python3 scripts/casper_lite_vlm_predict_one.py --provider openai --model gpt-4o-mini --image-detail low",
            )
        )
        self.timeout_sec = float(rospy.get_param("~timeout_sec", 12.0))
        self.min_trigger_interval_sec = float(rospy.get_param("~min_trigger_interval_sec", 1.0))
        self.queue_latest_when_busy = _parse_bool(rospy.get_param("~queue_latest_when_busy", True))
        self.min_displacement_m = float(rospy.get_param("~min_displacement_m", 0.015))
        self.trajectory_history_sec = float(rospy.get_param("~trajectory_history_sec", 3.0))
        self.trajectory_history_max_points = int(rospy.get_param("~trajectory_history_max_points", 20))
        self.trajectory_sample_period_sec = float(rospy.get_param("~trajectory_sample_period_sec", 0.10))
        self.save_image_width = int(rospy.get_param("~save_image_width", 384))
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", 70))
        self.self_consistency_k = int(rospy.get_param("~self_consistency_k", 3))
        self.agreement_threshold = int(rospy.get_param("~agreement_threshold", 2))
        self.early_stop_on_agreement = _parse_bool(rospy.get_param("~early_stop_on_agreement", True))
        self.confidence_threshold = float(rospy.get_param("~confidence_threshold", 0.0))
        self.temporal_stability_enabled = _parse_bool(rospy.get_param("~temporal_stability_enabled", False))
        self.temporal_stability_window = max(1, int(rospy.get_param("~temporal_stability_window", 1)))
        self.temporal_stability_min_matches = max(1, int(rospy.get_param("~temporal_stability_min_matches", 1)))
        self.temporal_bypass_on_unanimous = _parse_bool(rospy.get_param("~temporal_bypass_on_unanimous", True))
        self.temporal_bypass_confidence_threshold = float(rospy.get_param("~temporal_bypass_confidence_threshold", 0.95))
        self.prompt_style = str(rospy.get_param("~prompt_style", "realtime_motion")).strip().lower()
        self.prompt_geometry_mode = str(rospy.get_param("~prompt_geometry_mode", "relative_only")).strip().lower()
        self.image_history_count = int(rospy.get_param("~image_history_count", 5))
        self.task_history_count = int(rospy.get_param("~task_history_count", 6))
        self.enable_semantic_map = _parse_bool(rospy.get_param("~enable_semantic_map", True))
        self.semantic_map_size = int(rospy.get_param("~semantic_map_size", 512))
        self.prompt_image_mode = str(rospy.get_param("~prompt_image_mode", "semantic_only")).strip().lower()
        self.visual_label_mode = str(rospy.get_param("~visual_label_mode", "id")).strip().lower()
        self.semantic_label_mode = str(rospy.get_param("~semantic_label_mode", "id")).strip().lower()
        self.wrist_candidate_marks = _parse_bool(rospy.get_param("~wrist_candidate_marks", False))
        self.visual_trajectory_arrows = _parse_bool(rospy.get_param("~visual_trajectory_arrows", True))
        self.semantic_region_mode = str(rospy.get_param("~semantic_region_mode", "ellipse")).strip().lower()
        self.semantic_workspace_bounds = {
            "x_min": float(rospy.get_param("~semantic_workspace_x_min", 0.20)),
            "x_max": float(rospy.get_param("~semantic_workspace_x_max", 0.90)),
            "y_min": float(rospy.get_param("~semantic_workspace_y_min", -0.40)),
            "y_max": float(rospy.get_param("~semantic_workspace_y_max", 0.45)),
        }
        self.trigger_on_top_goal_change = _parse_bool(rospy.get_param("~trigger_on_top_goal_change", False))
        self.trigger_on_probability_crossing = _parse_bool(rospy.get_param("~trigger_on_probability_crossing", False))
        self.trigger_on_selection = _parse_bool(rospy.get_param("~trigger_on_selection", False))
        self.trigger_on_timer = _parse_bool(rospy.get_param("~trigger_on_timer", True))
        self.timer_period_sec = float(rospy.get_param("~timer_period_sec", 0.5))
        self.max_observation_age_sec = float(rospy.get_param("~max_observation_age_sec", 6.0))
        self.max_pose_drift_m = float(rospy.get_param("~max_pose_drift_m", 0.12))
        self.status_period_sec = float(rospy.get_param("~status_period_sec", 2.0))
        self.post_reset_cooldown_sec = float(rospy.get_param("~post_reset_cooldown_sec", 3.0))
        self.probability_crossing_threshold = float(rospy.get_param("~probability_crossing_threshold", 0.6))

        os.makedirs(self.frame_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_handle = None
        if self.log_predictions:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_path = os.path.join(self.log_dir, "casper_online_predictions_{}.jsonl".format(stamp))
            self.log_handle = open(self.log_path, "a", encoding="utf-8")
        else:
            self.log_path = ""
        self.bridge = CvBridge()
        self.lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.condition = threading.Condition()
        self.label_to_meta, self.tag_id_to_meta = self._load_object_map()

        self.latest_image = None
        self.latest_image_stamp = None
        self.latest_image_frame = ""
        self.latest_ee_position = {}
        self.latest_ee_stamp_sec = None
        self.ee_history = deque(maxlen=max(2, self.trajectory_history_max_points))
        self.joystick_history = deque()
        self.observation_history = deque(maxlen=max(1, self.image_history_count))
        self.task_history = deque(maxlen=max(1, self.task_history_count))
        self.current_context = {}
        self.current_trial_key = ""
        self.current_episode_key = ""
        self.candidate_labels = []
        self.candidate_poses = {}
        self.candidate_uv = {}
        self.allowed_tag_ids = set()
        self.last_distribution = []
        self.top_goal_label = ""
        self.top_probability = 0.0
        self.selected_grasp_label = ""
        self.execution_state = ""
        self.control_phase = "idle"
        self.pending_snapshot = None
        self.worker_busy = False
        self.deferred_trigger_reason = ""
        self.deferred_trigger_requested_wall_sec = None
        self.recent_confident_intents = deque(maxlen=max(1, self.temporal_stability_window))
        self.active_prediction_processes = set()
        self.last_trigger_at = 0.0
        self.last_status_reason = "starting"
        self.reset_generation = 0
        self.next_request_id = 1
        self.suppress_until_sec = 0.0
        self.last_published_prediction = None
        self.motion_seen = False

        self.prediction_pub = rospy.Publisher("/casper_lite/prediction", String, queue_size=10)
        self.predicted_intent_pub = rospy.Publisher("/casper_lite/predicted_intent", String, queue_size=10)
        self.confidence_pub = rospy.Publisher("/casper_lite/confidence", Float32, queue_size=10)
        self.agreement_pub = rospy.Publisher("/casper_lite/agrees_with_online", Bool, queue_size=10)
        self.status_pub = rospy.Publisher("/casper_lite/status", String, queue_size=10)

        rospy.Subscriber(self.image_topic, Image, self._image_cb, queue_size=1)
        rospy.Subscriber(self.end_effector_topic, EndpointState, self._ee_cb, queue_size=50)
        rospy.Subscriber(self.joy_topic, Joy, self._joy_cb, queue_size=50)
        rospy.Subscriber(self.candidates_topic, Detection2DArray, self._candidates_cb, queue_size=1)
        rospy.Subscriber(self.allowed_ids_topic, Int32MultiArray, self._allowed_ids_cb, queue_size=1)
        rospy.Subscriber(self.trial_context_topic, String, self._trial_context_cb, queue_size=10)
        rospy.Subscriber(self.study_event_topic, String, self._study_event_cb, queue_size=50)
        rospy.Subscriber(self.execution_state_topic, String, self._execution_state_cb, queue_size=10)
        rospy.Subscriber(self.top_goal_topic, String, self._top_goal_cb, queue_size=10)
        rospy.Subscriber(self.top_probability_topic, Float32, self._top_probability_cb, queue_size=10)
        rospy.Subscriber(self.distribution_topic, Float32MultiArray, self._distribution_cb, queue_size=10)
        rospy.Subscriber(self.selected_grasp_label_topic, String, self._selected_label_cb, queue_size=10)
        rospy.Subscriber(self.manual_label_state_topic, String, self._manual_label_state_cb, queue_size=10)
        rospy.on_shutdown(self._shutdown)

        self.worker = threading.Thread(target=self._worker_loop)
        self.worker.daemon = True
        self.worker.start()
        rospy.Timer(rospy.Duration(max(0.5, self.status_period_sec)), self._status_timer_cb)
        if self.trigger_on_timer:
            rospy.Timer(rospy.Duration(max(0.2, self.timer_period_sec)), lambda _event: self._trigger("timer"))
        rospy.loginfo("[casper_lite_online] observe-only VLM node started prediction_log=%s", self.log_path or "disabled")

    def _load_object_map(self):
        if not os.path.exists(self.object_map_yaml):
            return {}, {}
        with open(self.object_map_yaml, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        entries = raw.get("tag_objects") or raw.get("candidate_objects") or {}
        label_map = {}
        tag_id_map = {}
        for key, meta in entries.items():
            if not isinstance(meta, dict):
                continue
            tag = str(key).strip()
            meta_with_id = dict(meta)
            meta_with_id["candidate_id"] = tag
            tag_id_map[tag] = meta_with_id
            label = str(meta.get("grasp_complete_label") or "").strip()
            if label:
                label_map[label] = meta_with_id
        return label_map, tag_id_map

    def _candidate_id_for_grasp_label(self, label):
        label = str(label or "").strip()
        if not label:
            return ""
        if label in self.tag_id_to_meta:
            return label
        meta = self.label_to_meta.get(label) or {}
        return str(meta.get("candidate_id") or "").strip()

    def _meta_for_candidate_id(self, candidate_id):
        return self.tag_id_to_meta.get(str(candidate_id or "").strip(), {}) or {}

    def _meta_for_grasp_label(self, label):
        label = str(label or "").strip()
        if not label:
            return {}
        if label in self.tag_id_to_meta:
            return self.tag_id_to_meta.get(label, {}) or {}
        return self.label_to_meta.get(label, {}) or {}

    def _skill_for_event_locked(self, event_name, meta):
        event_name = str(event_name or "").strip().lower()
        step = str((self.current_context or {}).get("active_step_id") or "").strip().lower()
        task = str((meta or {}).get("task") or "").strip().lower()
        category = str((meta or {}).get("category") or "").strip().lower()
        if event_name in ("release_complete",) or "place" in step or task == "place" or category == "destination":
            return "Place"
        if "pour" in step or task == "pour" or event_name == "pour_complete":
            return "Pour"
        return "Pick"

    def _append_task_history_locked(self, event_name, grasp_label="", status=""):
        event_name = str(event_name or "").strip().lower()
        grasp_label = str(grasp_label or "").strip()
        candidate_id = self._candidate_id_for_grasp_label(grasp_label)
        meta = self._meta_for_grasp_label(grasp_label) if grasp_label else self._meta_for_candidate_id(candidate_id)
        if not candidate_id and not event_name:
            return
        status = str(status or "").strip()
        if not status:
            if event_name in ("grasp_complete", "release_complete", "pour_complete"):
                status = "completed"
            elif event_name == "auto_complete":
                status = "stage_completed"
            elif event_name == "auto_stalled":
                status = "failed"
            elif event_name in ("confirm_cancel", "casper_confirm_reject"):
                status = "cancelled"
            elif event_name in ("auto_start", "pour_start"):
                status = "started"
            else:
                status = "selected"
        self.task_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "event": event_name,
                "status": status,
                "skill": self._skill_for_event_locked(event_name, meta),
                "candidate_id": candidate_id,
                "object_name": str((meta or {}).get("object_name") or "").strip(),
                "category": str((meta or {}).get("category") or "").strip(),
                "grasp_label": grasp_label,
                "task_phase": str((self.current_context or {}).get("active_step_id") or "").strip(),
            }
        )

    def _trial_key(self, context):
        if not context:
            return ""
        return "::".join(
            str(context.get(key) or "").strip()
            for key in ("session_id", "participant_id", "condition_id", "block_id", "active_task_id", "active_step_id")
        )

    def _episode_key(self, context):
        if not context:
            return ""
        return "::".join(
            str(context.get(key) or "").strip()
            for key in ("session_id", "participant_id", "condition_id", "block_id", "active_task_id")
        )

    def _image_cb(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "[casper_lite_online] image conversion failed: %s", exc)
            return
        with self.lock:
            self.latest_image = image
            self.latest_image_stamp = msg.header.stamp.to_sec() if msg.header.stamp != rospy.Time(0) else rospy.Time.now().to_sec()
            self.latest_image_frame = str(msg.header.frame_id or "")

    def _ee_cb(self, msg):
        now_sec = msg.header.stamp.to_sec() if msg.header.stamp != rospy.Time(0) else rospy.Time.now().to_sec()
        pose = msg.pose
        sample = {
            "stamp": now_sec,
            "ee_position": {
                "x": float(pose.position.x),
                "y": float(pose.position.y),
                "z": float(pose.position.z),
            },
        }
        with self.lock:
            self.latest_ee_position = dict(sample["ee_position"])
            self.latest_ee_stamp_sec = now_sec
            if self.control_phase != "teleop":
                return
            if time.time() < self.suppress_until_sec:
                self.ee_history.clear()
                self.joystick_history.clear()
                self.motion_seen = False
                return
            if self.ee_history:
                elapsed = now_sec - float(self.ee_history[-1].get("stamp", 0.0))
                if elapsed < max(0.0, self.trajectory_sample_period_sec):
                    return
            self.ee_history.append(sample)
            cutoff = now_sec - max(0.1, self.trajectory_history_sec)
            while self.ee_history and float(self.ee_history[0].get("stamp", 0.0)) < cutoff:
                self.ee_history.popleft()

    def _joy_cb(self, msg):
        axes = list(msg.axes)
        x = 0.0
        y = 0.0
        if 0 <= self.joystick_direction_x_axis < len(axes):
            x = float(axes[self.joystick_direction_x_axis]) * self.joystick_direction_x_sign
        if 0 <= self.joystick_direction_y_axis < len(axes):
            y = float(axes[self.joystick_direction_y_axis]) * self.joystick_direction_y_sign
        magnitude = math.sqrt(x * x + y * y)
        now_sec = rospy.Time.now().to_sec()
        sample = {
            "stamp": now_sec,
            "xy": [x, y],
            "magnitude": magnitude,
            "active": magnitude >= self.joystick_direction_threshold,
        }
        with self.lock:
            if self.control_phase != "teleop":
                return
            self.joystick_history.append(sample)
            cutoff = now_sec - max(0.1, self.trajectory_history_sec)
            while self.joystick_history and float(self.joystick_history[0].get("stamp", 0.0)) < cutoff:
                self.joystick_history.popleft()

    def _candidates_cb(self, msg):
        labels = []
        poses = {}
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0]
            label = str(int(hyp.id))
            labels.append(label)
            p = hyp.pose.pose.position
            poses[label] = {"x": float(p.x), "y": float(p.y), "z": float(p.z)}
        with self.lock:
            self.candidate_labels = sorted(set(labels), key=lambda value: int(value) if value.lstrip("-").isdigit() else value)
            self.candidate_poses = poses

    def _manual_label_state_cb(self, msg):
        try:
            payload = json.loads(str(msg.data))
        except Exception:
            return
        uv_by_id = {}
        for item in payload.get("labeled_objects") or []:
            try:
                candidate_id = str(int(item.get("candidate_id")))
                center_uv = item.get("center_uv") or []
                if len(center_uv) >= 2:
                    uv_by_id[candidate_id] = [float(center_uv[0]), float(center_uv[1])]
            except Exception:
                continue
        with self.lock:
            self.candidate_uv.update(uv_by_id)

    def _allowed_ids_cb(self, msg):
        with self.lock:
            self.allowed_tag_ids = set(str(int(v)) for v in list(msg.data))

    def _trial_context_cb(self, msg):
        try:
            context = json.loads(str(msg.data))
        except Exception:
            context = {}
        should_reset = False
        with self.lock:
            next_key = self._trial_key(context)
            next_episode_key = self._episode_key(context)
            if next_key != self.current_trial_key:
                self.ee_history.clear()
                self.joystick_history.clear()
                self.observation_history.clear()
                if next_episode_key != self.current_episode_key:
                    self.task_history.clear()
                self.pending_snapshot = None
                self.deferred_trigger_reason = ""
                self.deferred_trigger_requested_wall_sec = None
                self.recent_confident_intents.clear()
                self.last_published_prediction = None
                self.motion_seen = False
                self.reset_generation += 1
                self.suppress_until_sec = time.time() + max(0.0, self.post_reset_cooldown_sec)
                self.control_phase = "teleop" if next_key else "idle"
                self.last_status_reason = "context_changed"
                should_reset = True
            self.current_context = context
            self.current_trial_key = next_key
            self.current_episode_key = next_episode_key
        if should_reset:
            self._publish_reset_prediction("context_changed")

    def _study_event_cb(self, msg):
        try:
            event = json.loads(str(msg.data))
        except Exception:
            event = {}
        name = str(event.get("event") or "").strip().lower()
        if not name:
            return
        confirmation_record = None
        if name in ("casper_confirm_accept", "casper_confirm_reject"):
            with self.lock:
                prediction = dict(self.last_published_prediction or {})
                try:
                    event_stamp_sec = float(event.get("stamp") or time.time())
                except (TypeError, ValueError):
                    event_stamp_sec = time.time()
                if prediction:
                    publish_stamp_sec = float(
                        prediction.get("prediction_publish_stamp_sec") or event_stamp_sec
                    )
                    observation_stamp_sec = float(
                        prediction.get("observation_snapshot_stamp_sec") or publish_stamp_sec
                    )
                    event_candidate_id = str(event.get("tag_id") or "").strip()
                    predicted_candidate_id = str(
                        prediction.get("predicted_candidate_id") or ""
                    ).strip()
                    confirmation_record = {
                        "record_type": "confirmation_event",
                        "timestamp": datetime.fromtimestamp(event_stamp_sec).isoformat(),
                        "event": name,
                        "accepted": name == "casper_confirm_accept",
                        "trial_key": str(self.current_trial_key or ""),
                        "request_id": prediction.get("request_id"),
                        "predicted_candidate_id": predicted_candidate_id,
                        "event_candidate_id": event_candidate_id,
                        "confirmation_matches_prediction": bool(
                            event_candidate_id
                            and predicted_candidate_id
                            and event_candidate_id == predicted_candidate_id
                        ),
                        "prediction_publish_stamp_sec": publish_stamp_sec,
                        "observation_snapshot_stamp_sec": observation_stamp_sec,
                        "confirmation_stamp_sec": event_stamp_sec,
                        "latency_sec_prediction_to_confirmation": max(
                            0.0, event_stamp_sec - publish_stamp_sec
                        ),
                        "latency_sec_observation_to_confirmation": max(
                            0.0, event_stamp_sec - observation_stamp_sec
                        ),
                    }
                self.last_published_prediction = None
        if confirmation_record is not None:
            self._write_prediction_log(confirmation_record)
        if name in ("auto_start", "pour_start"):
            with self.lock:
                grasp_label = str(event.get("grasp_id") or event.get("selected_grasp_label") or "").strip()
                self._append_task_history_locked(name, grasp_label=grasp_label, status="started")
                self.control_phase = "autonomous"
            return
        if name in (
            "auto_complete",
            "auto_stalled",
            "grasp_complete",
            "release_complete",
            "pour_complete",
            "confirm_cancel",
        ):
            with self.lock:
                grasp_label = str(event.get("grasp_id") or event.get("selected_grasp_label") or "").strip()
                self._append_task_history_locked(name, grasp_label=grasp_label)
                self.control_phase = "teleop" if self.current_trial_key else "idle"
                self.ee_history.clear()
                self.joystick_history.clear()
                self.observation_history.clear()
                self.motion_seen = False
                self.pending_snapshot = None
                self.deferred_trigger_reason = ""
                self.deferred_trigger_requested_wall_sec = None
                self.recent_confident_intents.clear()
                self.last_published_prediction = None
                self.reset_generation += 1
                self.suppress_until_sec = time.time() + max(0.0, self.post_reset_cooldown_sec)
                self.last_status_reason = "{}_reset_history".format(name)
            self._publish_reset_prediction("{}_reset_history".format(name))
            return
        if self.trigger_on_selection and name in (
            "auto_select_pregrasp",
            "joystick_event_select",
            "joystick_retarget_select",
            "confirm_accept",
        ):
            self._trigger(name)

    def _execution_state_cb(self, msg):
        state = str(msg.data).strip().lower()
        with self.lock:
            self.execution_state = state
            if state.startswith("exec_") or state in ("retreat_before_pregrasp",):
                self.control_phase = "autonomous"
            elif state in ("", "idle", "done", "wait_pregrasp_confirm") and self.current_trial_key:
                self.control_phase = "teleop"

    def _publish_reset_prediction(self, reason):
        payload = {
            "timestamp": datetime.now().isoformat(),
            "reset": True,
            "predicted_candidate_id": "",
            "model_confidence": 0.0,
            "self_consistency_confidence": 0.0,
            "confident": False,
            "failure_reason": str(reason),
        }
        self.prediction_pub.publish(json.dumps(payload, sort_keys=True))
        self.status_pub.publish(String("prediction_reset reason={}".format(reason)))

    def _top_goal_cb(self, msg):
        with self.lock:
            next_goal = str(msg.data).strip()
            changed = bool(next_goal and next_goal != self.top_goal_label)
            self.top_goal_label = next_goal
        if changed and self.trigger_on_top_goal_change:
            self._trigger("top_goal_change")

    def _top_probability_cb(self, msg):
        should_trigger = False
        with self.lock:
            previous = float(self.top_probability)
            self.top_probability = float(msg.data)
            should_trigger = (
                self.trigger_on_probability_crossing
                and previous < self.probability_crossing_threshold
                and self.top_probability >= self.probability_crossing_threshold
            )
        if should_trigger:
            self._trigger("probability_crossing")

    def _distribution_cb(self, msg):
        with self.lock:
            self.last_distribution = [float(v) for v in list(msg.data)]

    def _selected_label_cb(self, msg):
        with self.lock:
            self.selected_grasp_label = str(msg.data).strip()

    def _subsample_ee_history_locked(self):
        points = list(self.ee_history)
        max_points = max(2, int(self.trajectory_history_max_points))
        if len(points) <= max_points:
            return points
        stride = float(len(points) - 1) / float(max_points - 1)
        return [points[int(round(i * stride))] for i in range(max_points)]

    def _trajectory_summary(self, points):
        if len(points) < 2:
            return {"available": False, "num_points": len(points)}
        start = points[0]["ee_position"]
        end = points[-1]["ee_position"]
        delta = {axis: float(end[axis]) - float(start[axis]) for axis in ("x", "y", "z")}
        displacement = math.sqrt(sum(delta[axis] * delta[axis] for axis in ("x", "y", "z")))
        duration = max(0.0, float(points[-1]["stamp"]) - float(points[0]["stamp"]))
        return {
            "available": True,
            "num_points": len(points),
            "start_stamp_sec": float(points[0]["stamp"]),
            "end_stamp_sec": float(points[-1]["stamp"]),
            "duration_sec": duration,
            "start_xyz": start,
            "end_xyz": end,
            "delta_xyz": delta,
            "displacement_m": displacement,
        }

    def _recent_motion_xy_locked(self, horizon_sec=1.0):
        points = list(self.ee_history)
        if len(points) < 2:
            return None
        end = points[-1]
        cutoff = float(end.get("stamp", 0.0)) - max(0.1, float(horizon_sec))
        start = points[0]
        for point in points:
            if float(point.get("stamp", 0.0)) >= cutoff:
                start = point
                break
        start_pos = start.get("ee_position") or {}
        end_pos = end.get("ee_position") or {}
        if not all(axis in start_pos and axis in end_pos for axis in ("x", "y")):
            return None
        dx = float(end_pos["x"]) - float(start_pos["x"])
        dy = float(end_pos["y"]) - float(start_pos["y"])
        distance = math.sqrt(dx * dx + dy * dy)
        if distance < 0.005:
            return None
        return {
            "start_xy": [float(start_pos["x"]), float(start_pos["y"])],
            "end_xy": [float(end_pos["x"]), float(end_pos["y"])],
            "unit_xy": [dx / distance, dy / distance],
            "displacement_xy_m": distance,
            "duration_sec": max(0.0, float(end.get("stamp", 0.0)) - float(start.get("stamp", 0.0))),
        }

    def _joystick_summary_locked(self):
        samples = list(self.joystick_history)
        if not samples:
            return {"available": False}
        active = [sample for sample in samples if sample.get("active")]
        mean_x = sum(float(sample["xy"][0]) for sample in active) / float(len(active)) if active else 0.0
        mean_y = sum(float(sample["xy"][1]) for sample in active) / float(len(active)) if active else 0.0
        mean_norm = math.sqrt(mean_x * mean_x + mean_y * mean_y)
        latest = samples[-1]
        return {
            "available": True,
            "samples": len(samples),
            "active_fraction": float(len(active)) / float(len(samples)),
            "currently_active": bool(latest.get("active")),
            "latest_magnitude": float(latest.get("magnitude") or 0.0),
            "mean_active_direction_xy": (
                [mean_x / mean_norm, mean_y / mean_norm] if mean_norm > 1e-6 else [0.0, 0.0]
            ),
        }

    def _candidate_rows_locked(self, image_scale=1.0):
        labels = list(self.candidate_labels)
        if self.allowed_tag_ids:
            labels = [label for label in labels if label in self.allowed_tag_ids]
        step = str((self.current_context or {}).get("active_step_id") or "").strip().lower()
        completed_pick_ids = {
            str(item.get("candidate_id") or "").strip()
            for item in self.task_history
            if str(item.get("event") or "").strip().lower() == "grasp_complete"
            and str(item.get("status") or "").strip().lower() == "completed"
        }
        feasible_labels = []
        for label in labels:
            meta = self.tag_id_to_meta.get(label, {})
            category = str(meta.get("category") or "").strip().lower()
            task = str(meta.get("task") or "").strip().lower()
            is_destination = category == "destination" or task == "place"
            if "place" in step and not is_destination:
                continue
            if any(token in step for token in ("select", "pick", "grasp")) and is_destination:
                continue
            if any(token in step for token in ("select", "pick", "grasp")) and label in completed_pick_ids:
                continue
            feasible_labels.append(label)
        labels = feasible_labels
        gripper_xy = None
        recent_motion = self._recent_motion_xy_locked()
        if self.ee_history:
            latest = self.ee_history[-1].get("ee_position") or {}
            if "x" in latest and "y" in latest:
                gripper_xy = (float(latest["x"]), float(latest["y"]))
        rows = []
        for label in labels:
            meta = self.tag_id_to_meta.get(label, {})
            category = str(meta.get("category") or "").strip()
            task = str(meta.get("task") or "").strip()
            if not task:
                task = "place" if category == "destination" else "pickup"
            position = self.candidate_poses.get(label, {})
            relative_to_gripper = {}
            if gripper_xy is not None and "x" in position and "y" in position:
                dx = float(position["x"]) - float(gripper_xy[0])
                dy = float(position["y"]) - float(gripper_xy[1])
                distance_xy = math.sqrt(dx * dx + dy * dy)
                relative_to_gripper = {
                    "distance_xy_m": distance_xy,
                    "direction_xy": [dx, dy],
                }
                if recent_motion is not None and distance_xy > 1e-6:
                    motion_x, motion_y = recent_motion["unit_xy"]
                    target_x = dx / distance_xy
                    target_y = dy / distance_xy
                    start_x, start_y = recent_motion["start_xy"]
                    start_dx = float(position["x"]) - start_x
                    start_dy = float(position["y"]) - start_y
                    start_distance = math.sqrt(start_dx * start_dx + start_dy * start_dy)
                    along = dx * motion_x + dy * motion_y
                    lateral = abs(dx * motion_y - dy * motion_x)
                    relative_to_gripper["recent_motion_alignment"] = motion_x * target_x + motion_y * target_y
                    relative_to_gripper["recent_progress_m"] = start_distance - distance_xy
                    relative_to_gripper["ahead_along_motion_m"] = along
                    relative_to_gripper["lateral_from_motion_ray_m"] = lateral
                    relative_to_gripper["behind_recent_motion"] = along < -0.01
            rows.append(
                {
                    "candidate_id": label,
                    "label": label,
                    "object_name": str(meta.get("object_name") or "").strip(),
                    "category": category,
                    "task_type": str((self.current_context or {}).get("active_step_id") or "").strip(),
                    "task_suitability": task,
                    "grasp_complete_label": str(meta.get("grasp_complete_label") or "").strip(),
                    "position": position,
                    "relative_to_gripper": relative_to_gripper,
                    "center_uv": [float(v) * float(image_scale) for v in self.candidate_uv.get(label, [])],
                }
            )
        distance_order = sorted(
            rows,
            key=lambda row: float((row.get("relative_to_gripper") or {}).get("distance_xy_m", 1e9)),
        )
        rank_by_id = {
            str(row.get("candidate_id") or ""): idx
            for idx, row in enumerate(distance_order, start=1)
        }
        rows.sort(
            key=lambda row: (
                0 if str(row.get("candidate_id") or "").lstrip("-").isdigit() else 1,
                int(row.get("candidate_id")) if str(row.get("candidate_id") or "").lstrip("-").isdigit() else str(row.get("candidate_id") or ""),
            )
        )
        for row in rows:
            rel = row.get("relative_to_gripper") or {}
            if rel:
                rel["rank_by_distance"] = rank_by_id.get(str(row.get("candidate_id") or ""))
        return rows

    def _resized_image_locked(self):
        if self.latest_image is None:
            return None, 1.0
        image = self.latest_image
        width = int(self.save_image_width)
        if width <= 0 or image.shape[1] <= width:
            return image.copy(), 1.0
        scale = float(width) / float(image.shape[1])
        height = max(1, int(round(float(image.shape[0]) * scale)))
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), scale

    def _trigger(self, reason, requested_wall_sec=None):
        now = time.time()
        trigger_requested_wall_sec = (
            float(requested_wall_sec) if requested_wall_sec is not None else now
        )
        with self.lock:
            if self.worker_busy:
                if self.queue_latest_when_busy:
                    self.deferred_trigger_reason = str(reason)
                    self.deferred_trigger_requested_wall_sec = trigger_requested_wall_sec
                    self.last_status_reason = "worker_busy_deferred {}".format(reason)
                else:
                    self.last_status_reason = "worker_busy"
                return False
            suppress_left = self.suppress_until_sec - now
            if suppress_left > 0.0:
                self.ee_history.clear()
                self.joystick_history.clear()
                self.motion_seen = False
                self.last_status_reason = "post_reset_cooldown {:.1f}s".format(suppress_left)
                return False
            if self.pending_snapshot is not None:
                self.last_status_reason = "prediction_pending"
                return False
            if self.latest_image is None:
                self.last_status_reason = "no_image"
                return False
            if not self.candidate_labels:
                self.last_status_reason = "no_candidates"
                return False
            if (now - self.last_trigger_at) < self.min_trigger_interval_sec:
                self.last_status_reason = "trigger_interval"
                return False
            trajectory = self._subsample_ee_history_locked()
            summary = self._trajectory_summary(trajectory)
            displacement = float(summary.get("displacement_m") or 0.0)
            if displacement >= self.min_displacement_m:
                self.motion_seen = True
            if not self.motion_seen:
                self.last_status_reason = "displacement_low {:.3f}m min={:.3f}m".format(
                    displacement, self.min_displacement_m
                )
                return False
            image, image_scale = self._resized_image_locked()
            if image is None:
                self.last_status_reason = "image_resize_failed"
                return False
            candidate_rows = self._candidate_rows_locked(image_scale=image_scale)
            if not candidate_rows:
                self.last_status_reason = "no_allowed_candidates_for_phase"
                return False
            self.last_trigger_at = now
            self.last_status_reason = "queued {}".format(reason)
            request_id = self.next_request_id
            self.next_request_id += 1
            self.pending_snapshot = {
                "request_id": request_id,
                "reason": str(reason),
                "timestamp": datetime.now().isoformat(),
                "stamp_sec": rospy.Time.now().to_sec(),
                "image": image,
                "image_stamp_sec": self.latest_image_stamp,
                "image_frame": self.latest_image_frame,
                "trial_context": dict(self.current_context),
                "trial_key": self.current_trial_key,
                "candidates": candidate_rows,
                "candidate_generation": {
                    "method": "task_constrained_registry",
                    "task_phase": str((self.current_context or {}).get("active_step_id") or ""),
                    "allowed_candidate_ids": sorted(self.allowed_tag_ids),
                    "output_candidate_ids": [str(item.get("candidate_id") or "") for item in candidate_rows],
                },
                "allowed_tag_ids": sorted(self.allowed_tag_ids),
                "top_goal_label": self.top_goal_label,
                "top_probability": self.top_probability,
                "distribution": list(self.last_distribution),
                "selected_grasp_label": self.selected_grasp_label,
                "selected_candidate_id": self._candidate_id_for_grasp_label(self.selected_grasp_label),
                "execution_state": self.execution_state,
                "control_phase": self.control_phase,
                "trajectory_history": trajectory,
                "trajectory_summary": summary,
                "joystick_summary": self._joystick_summary_locked(),
                "task_history": list(self.task_history),
                "semantic_workspace_bounds": dict(self.semantic_workspace_bounds),
                "_reset_generation": self.reset_generation,
                "_candidate_signature": self._candidate_signature_locked(),
                "_snapshot_wall_time_sec": now,
                "_trigger_requested_wall_time_sec": trigger_requested_wall_sec,
                "_queue_enqueued_wall_time_sec": time.time(),
            }
        with self.condition:
            self.condition.notify()
        return True

    def _candidate_signature_locked(self):
        return {
            "candidate_ids": sorted(str(value) for value in self.candidate_labels),
            "allowed_ids": sorted(str(value) for value in self.allowed_tag_ids),
            "trial_key": str(self.current_trial_key or ""),
        }

    def _stale_prediction_reason_locked(self, row):
        if int(row.get("_reset_generation", -1)) != int(self.reset_generation):
            return "state_generation_changed"
        if row.get("_candidate_signature") != self._candidate_signature_locked():
            return "candidate_set_changed"
        age_sec = time.time() - float(row.get("_snapshot_wall_time_sec") or time.time())
        if self.max_observation_age_sec > 0.0 and age_sec > self.max_observation_age_sec:
            return "observation_age {:.3f}s max={:.3f}s".format(age_sec, self.max_observation_age_sec)
        snapshot_end = (row.get("trajectory_summary") or {}).get("end_xyz") or {}
        current_end = (self.ee_history[-1].get("ee_position") if self.ee_history else {}) or {}
        if snapshot_end and current_end and self.max_pose_drift_m > 0.0:
            drift = math.sqrt(
                sum(
                    (float(current_end.get(axis, 0.0)) - float(snapshot_end.get(axis, 0.0))) ** 2
                    for axis in ("x", "y", "z")
                )
            )
            if drift > self.max_pose_drift_m:
                return "pose_drift {:.3f}m max={:.3f}m".format(drift, self.max_pose_drift_m)
        return ""

    def _response_motion_locked(self, row):
        snapshot_end = (row.get("trajectory_summary") or {}).get("end_xyz") or {}
        current_end = dict(self.latest_ee_position or {})
        drift_m = None
        if snapshot_end and current_end:
            drift_m = math.sqrt(
                sum(
                    (float(current_end.get(axis, 0.0)) - float(snapshot_end.get(axis, 0.0))) ** 2
                    for axis in ("x", "y", "z")
                )
            )
        return current_end, self.latest_ee_stamp_sec, drift_m

    def _timing_payload(
        self,
        row,
        worker_start_sec,
        render_start_sec,
        render_end_sec,
        prompt_start_sec,
        prompt_end_sec,
        backend_start_sec,
        backend_end_sec,
        decision_ready_sec,
        current_ee_position,
        current_ee_stamp_sec,
        pose_drift_m,
    ):
        trigger_requested_sec = float(
            row.get("_trigger_requested_wall_time_sec")
            or row.get("_snapshot_wall_time_sec")
            or worker_start_sec
        )
        snapshot_sec = float(row.get("_snapshot_wall_time_sec") or worker_start_sec)
        queue_sec = float(row.get("_queue_enqueued_wall_time_sec") or snapshot_sec)
        image_stamp_sec = row.get("image_stamp_sec")
        trajectory_end_stamp_sec = (row.get("trajectory_summary") or {}).get("end_stamp_sec")
        try:
            image_age_sec = max(0.0, snapshot_sec - float(image_stamp_sec))
        except (TypeError, ValueError):
            image_age_sec = None
        try:
            trajectory_age_sec = max(0.0, snapshot_sec - float(trajectory_end_stamp_sec))
        except (TypeError, ValueError):
            trajectory_age_sec = None
        payload = {
            "trigger_requested_stamp_sec": trigger_requested_sec,
            "observation_snapshot_stamp_sec": snapshot_sec,
            "image_capture_stamp_sec": image_stamp_sec,
            "trajectory_end_stamp_sec": trajectory_end_stamp_sec,
            "queue_enqueued_stamp_sec": queue_sec,
            "worker_start_stamp_sec": worker_start_sec,
            "render_start_stamp_sec": render_start_sec,
            "render_end_stamp_sec": render_end_sec,
            "prompt_start_stamp_sec": prompt_start_sec,
            "prompt_end_stamp_sec": prompt_end_sec,
            "backend_start_stamp_sec": backend_start_sec,
            "backend_end_stamp_sec": backend_end_sec,
            "decision_ready_stamp_sec": decision_ready_sec,
            "response_ee_stamp_sec": current_ee_stamp_sec,
            "response_ee_position": current_ee_position,
            "snapshot_ee_position": (row.get("trajectory_summary") or {}).get("end_xyz") or {},
            "pose_drift_during_inference_m": pose_drift_m,
            "latency_sec_trigger_deferred_wait": max(0.0, snapshot_sec - trigger_requested_sec),
            "latency_sec_image_at_snapshot": image_age_sec,
            "latency_sec_trajectory_at_snapshot": trajectory_age_sec,
            "latency_sec_queue_wait": max(0.0, worker_start_sec - queue_sec),
            "latency_sec_visual_render": max(0.0, render_end_sec - render_start_sec),
            "latency_sec_prompt_build": max(0.0, prompt_end_sec - prompt_start_sec),
            "latency_sec_backend_wall": max(0.0, backend_end_sec - backend_start_sec),
            "latency_sec_decision_postprocess": max(0.0, decision_ready_sec - backend_end_sec),
            "latency_sec_observation_to_decision": max(0.0, decision_ready_sec - snapshot_sec),
            "latency_sec_trigger_to_decision": max(0.0, decision_ready_sec - trigger_requested_sec),
        }
        return payload

    def _status_timer_cb(self, _event):
        with self.lock:
            if self.worker_busy:
                if self.deferred_trigger_reason:
                    reason = "worker_busy_deferred {}".format(self.deferred_trigger_reason)
                else:
                    reason = "worker_busy"
            elif self.pending_snapshot is not None:
                reason = "prediction_pending"
            elif self.latest_image is None:
                reason = "no_image"
            elif not self.candidate_labels:
                reason = "no_candidates"
            else:
                suppress_left = self.suppress_until_sec - time.time()
                if suppress_left > 0.0:
                    self.ee_history.clear()
                    self.joystick_history.clear()
                    self.motion_seen = False
                    reason = "post_reset_cooldown {:.1f}s".format(suppress_left)
                else:
                    trajectory = self._subsample_ee_history_locked()
                    summary = self._trajectory_summary(trajectory)
                    displacement = float(summary.get("displacement_m") or 0.0)
                    if displacement >= self.min_displacement_m:
                        self.motion_seen = True
                    if not self.motion_seen:
                        reason = "displacement_low {:.3f}m min={:.3f}m".format(displacement, self.min_displacement_m)
                    elif not self.trigger_on_timer:
                        reason = "ready_waiting_for_event timer_disabled"
                    else:
                        reason = self.last_status_reason or "ready"
            self.last_status_reason = reason
        self.status_pub.publish(String("waiting_for_trigger reason={}".format(reason)))

    def _write_visual_prompt(self, snapshot):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        raw_path = os.path.join(self.frame_dir, "{}_{}_raw.jpg".format(stamp, snapshot["reason"]))
        cv2.imwrite(raw_path, snapshot["image"], [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        row = dict(snapshot)
        row.pop("image", None)
        row["image_path"] = raw_path
        rendered_path = render_row(
            row,
            self.frame_dir,
            label_mode=self.visual_label_mode,
            draw_candidates=self.wrist_candidate_marks,
            draw_trajectory=self.visual_trajectory_arrows,
        )
        if rendered_path:
            row["original_image_path"] = raw_path
            row["image_path"] = rendered_path
            row["visual_prompting"] = {
                "type": "casper_lite_overlay",
                "candidate_marks": bool(self.wrist_candidate_marks),
                "gripper_end_marker": bool(self.visual_trajectory_arrows),
                "trajectory_arrows": bool(self.visual_trajectory_arrows),
                "projection": "table_xy_affine_to_image",
                "uses_center_uv_when_available": True,
            }
        if self.enable_semantic_map:
            semantic_history_paths = []
            trajectory = list(row.get("trajectory_history") or [])
            frame_count = max(1, int(self.image_history_count))
            if trajectory:
                indices = sorted(
                    set(int(round(value)) for value in np.linspace(0, len(trajectory) - 1, min(frame_count, len(trajectory))))
                )
            else:
                indices = []
            for frame_number, end_index in enumerate(indices, start=1):
                frame_row = dict(row)
                start_index = max(0, end_index - 14)
                frame_row["trajectory_history"] = trajectory[start_index : end_index + 1]
                frame_row["_line_no"] = frame_number
                semantic_path = render_semantic_map(
                    frame_row,
                    self.frame_dir,
                    size_px=self.semantic_map_size,
                    label_mode=self.semantic_label_mode,
                    region_mode=self.semantic_region_mode,
                    draw_trajectory=self.visual_trajectory_arrows,
                )
                if semantic_path:
                    semantic_history_paths.append(semantic_path)
            if semantic_history_paths:
                row["semantic_history_paths"] = semantic_history_paths
                row["semantic_map_path"] = semantic_history_paths[-1]
                row.setdefault("visual_prompting", {})
                row["visual_prompting"]["semantic_topdown_map"] = True
                row["visual_prompting"]["semantic_region_mode"] = self.semantic_region_mode
                row["visual_prompting"]["semantic_temporal_frames"] = len(semantic_history_paths)
        if self.prompt_image_mode in ("composite", "combined", "single"):
            composite_path = self._write_composite_prompt_image(row)
            if composite_path:
                row["composite_image_path"] = composite_path
                row.setdefault("visual_prompting", {})
                row["visual_prompting"]["composite_prompt_image"] = True
        return row

    def _write_composite_prompt_image(self, row):
        wrist_path = str(row.get("image_path") or "").strip()
        semantic_path = str(row.get("semantic_map_path") or "").strip()
        if not wrist_path or not semantic_path:
            return ""
        if not os.path.exists(wrist_path) or not os.path.exists(semantic_path):
            return ""
        wrist = cv2.imread(wrist_path, cv2.IMREAD_COLOR)
        semantic = cv2.imread(semantic_path, cv2.IMREAD_COLOR)
        if wrist is None or semantic is None:
            return ""

        target_h = max(1, min(384, max(int(wrist.shape[0]), int(semantic.shape[0]))))

        def resize_to_height(image, height):
            scale = float(height) / float(max(1, image.shape[0]))
            width = max(1, int(round(float(image.shape[1]) * scale)))
            return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

        wrist = resize_to_height(wrist, target_h)
        semantic = resize_to_height(semantic, target_h)
        gap = 8
        label_h = 28
        canvas_h = target_h + label_h
        canvas_w = int(wrist.shape[1]) + gap + int(semantic.shape[1])
        canvas = np.full((canvas_h, canvas_w, 3), 18, dtype=np.uint8)
        canvas[label_h:, : wrist.shape[1]] = wrist
        semantic_x = int(wrist.shape[1]) + gap
        canvas[label_h:, semantic_x : semantic_x + semantic.shape[1]] = semantic
        cv2.putText(
            canvas,
            "WRIST: auxiliary local view",
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "TOP-DOWN: primary semantic map",
            (semantic_x + 8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        root, _ext = os.path.splitext(wrist_path)
        composite_path = "{}_composite.jpg".format(root)
        ok = cv2.imwrite(composite_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        return composite_path if ok else ""

    def _prompt_image_paths_for_row_locked(self, row):
        mode = str(self.prompt_image_mode or "separate").strip().lower()
        wrist_path = str(row.get("image_path") or "").strip()
        semantic_path = str(row.get("semantic_map_path") or "").strip()
        composite_path = str(row.get("composite_image_path") or "").strip()
        if mode in ("composite", "combined", "single"):
            return [path for path in (composite_path, semantic_path, wrist_path) if path][:1], False
        if mode in ("semantic_only", "map_only", "topdown_only"):
            semantic_history = [
                str(path)
                for path in row.get("semantic_history_paths") or []
                if str(path).strip()
            ]
            if semantic_history:
                return semantic_history[-max(1, self.image_history_count):], False
            return [semantic_path] if semantic_path else [], False
        if mode in ("wrist_only", "camera_only"):
            return [wrist_path] if wrist_path else [], False

        image_history_paths = [
            str(item.get("image_path") or "")
            for item in list(self.observation_history)[-max(1, self.image_history_count):]
            if str(item.get("image_path") or "").strip()
        ]
        if semantic_path:
            image_history_paths.append(semantic_path)
        return image_history_paths, True

    def _episode_from_row(self, row, image_history_paths=None, include_semantic_map_path=True):
        context = row.get("trial_context") or {}
        task_id = str(context.get("active_task_id") or "casper_observation")
        step_id = str(context.get("active_step_id") or "")
        instruction = self._english_instruction_for_step(step_id)
        return {
            "episode_id": "{}_{}".format(row.get("trial_key") or "online", row.get("reason") or "trigger"),
            "trial_key": str(row.get("trial_key") or ""),
            "save_reason": str(row.get("reason") or ""),
            "scene_id": task_id,
            "view_id": str(row.get("reason") or "online"),
            "image_path": str(row.get("image_path") or ""),
            "semantic_map_path": str(row.get("semantic_map_path") or "") if include_semantic_map_path else "",
            "image_history_paths": list(image_history_paths or []),
            "prompt_image_mode": self.prompt_image_mode,
            "prompt_style": self.prompt_style,
            "prompt_geometry_mode": self.prompt_geometry_mode,
            "instruction": instruction,
            "task_type": step_id,
            "correct_candidate_id": "",
            "slot_assignment": {},
            "trajectory_history": row.get("trajectory_history") or [],
            "trajectory_summary": row.get("trajectory_summary") or {},
            "joystick_summary": row.get("joystick_summary") or {},
            "task_history": row.get("task_history") or [],
            "candidates": row.get("candidates") or [],
        }

    def _english_instruction_for_step(self, step_id):
        step = str(step_id or "").strip().lower()
        if step == "select_sandwich_item":
            return "Infer which sandwich ingredient the user intends to pick."
        if step == "place_sandwich_item":
            return "Infer where the user intends to place the held sandwich ingredient."
        if "place" in step:
            return "Infer which destination the user intends to place the held object on."
        if "select" in step or "pick" in step or "grasp" in step:
            return "Infer which object the user intends to pick."
        return "Infer the user's intended target from the visual observation and teleoperation trajectory."

    def _run_prediction(self, episode, prompt):
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("LC_ALL", "C.UTF-8")
        env.setdefault("LANG", "C.UTF-8")
        proc = subprocess.Popen(
            self.predict_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            encoding="utf-8",
            env=env,
            shell=True,
            start_new_session=True,
        )
        with self.lock:
            self.active_prediction_processes.add(proc)
        try:
            stdout, stderr = proc.communicate(input=prompt, timeout=self.timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            raise RuntimeError("prediction timeout after {:.1f}s stderr={}".format(self.timeout_sec, str(stderr).strip()))
        finally:
            with self.lock:
                self.active_prediction_processes.discard(proc)
        valid_ids = [str(row.get("candidate_id") or "") for row in episode["candidates"]]
        parsed = parse_model_response(stdout, valid_ids)
        parsed["returncode"] = int(proc.returncode)
        parsed["stderr"] = str(stderr or "").strip()
        parsed["stdout"] = str(stdout or "").strip()
        if proc.returncode != 0 and not parsed.get("intent_id"):
            parsed["reason"] = parsed.get("reason") or "prediction_failed rc={} stderr={}".format(proc.returncode, str(stderr or "").strip())
        return parsed

    def _run_prediction_with_latency(self, episode, prompt):
        start = time.time()
        try:
            pred = self._run_prediction(episode, prompt)
        except Exception as exc:
            pred = {
                "intent_id": "",
                "confidence": 0.0,
                "reason": "prediction_failed: {}".format(exc),
                "raw_response": "",
                "returncode": -1,
                "stderr": str(exc),
                "stdout": "",
            }
        pred["latency_sec"] = time.time() - start
        return pred

    def _kill_active_prediction_processes(self):
        with self.lock:
            processes = list(self.active_prediction_processes)
        for proc in processes:
            try:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def _run_self_consistency_predictions(self, episode, prompt):
        k = max(1, int(self.self_consistency_k))
        batch_start = time.time()
        if k == 1:
            predictions = [self._run_prediction_with_latency(episode, prompt)]
            early_stopped = False
        elif self.early_stop_on_agreement:
            predictions = []
            early_stopped = False
            pool = ThreadPoolExecutor(max_workers=k)
            futures = [pool.submit(self._run_prediction_with_latency, episode, prompt) for _ in range(k)]
            try:
                for future in as_completed(futures):
                    predictions.append(future.result())
                    votes = Counter(str(p.get("intent_id") or "") for p in predictions if p.get("intent_id"))
                    if not votes:
                        continue
                    _intent_id, vote_count = votes.most_common(1)[0]
                    if vote_count >= self.agreement_threshold:
                        early_stopped = True
                        break
            finally:
                if early_stopped:
                    for future in futures:
                        if not future.done():
                            future.cancel()
                    self._kill_active_prediction_processes()
                    pool.shutdown(wait=False)
                else:
                    pool.shutdown(wait=True)
        else:
            early_stopped = False
            predictions = []
            with ThreadPoolExecutor(max_workers=k) as pool:
                futures = [pool.submit(self._run_prediction_with_latency, episode, prompt) for _ in range(k)]
                for future in as_completed(futures):
                    predictions.append(future.result())
        batch_latency = time.time() - batch_start
        latencies = [float(pred.get("latency_sec") or 0.0) for pred in predictions]
        return predictions, latencies, batch_latency, early_stopped

    def _update_temporal_stability_locked(self, intent_id, self_consistency_confident, vote_count, model_confidence):
        window = max(1, int(self.temporal_stability_window))
        min_matches = max(1, min(window, int(self.temporal_stability_min_matches)))
        if self.recent_confident_intents.maxlen != window:
            recent = list(self.recent_confident_intents)[-window:]
            self.recent_confident_intents = deque(recent, maxlen=window)

        stable_id = str(intent_id or "").strip() if self_consistency_confident else ""
        self.recent_confident_intents.append(stable_id)
        recent = list(self.recent_confident_intents)
        count = sum(1 for value in recent if stable_id and value == stable_id)
        if not self.temporal_stability_enabled:
            return {
                "enabled": False,
                "confident": True,
                "count": count,
                "window": window,
                "min_matches": min_matches,
                "recent": recent,
                "reason": "disabled",
            }
        if (
            self.temporal_bypass_on_unanimous
            and stable_id
            and self_consistency_confident
            and int(vote_count) >= max(1, int(self.self_consistency_k))
            and float(model_confidence) >= float(self.temporal_bypass_confidence_threshold)
        ):
            return {
                "enabled": True,
                "confident": True,
                "count": count,
                "window": window,
                "min_matches": min_matches,
                "recent": recent,
                "reason": "unanimous_bypass",
            }
        if not stable_id:
            return {
                "enabled": True,
                "confident": False,
                "count": 0,
                "window": window,
                "min_matches": min_matches,
                "recent": recent,
                "reason": "self_consistency_or_intent_missing",
            }
        if len(recent) < min_matches:
            return {
                "enabled": True,
                "confident": False,
                "count": count,
                "window": window,
                "min_matches": min_matches,
                "recent": recent,
                "reason": "stability_history_short",
            }
        if count < min_matches:
            return {
                "enabled": True,
                "confident": False,
                "count": count,
                "window": window,
                "min_matches": min_matches,
                "recent": recent,
                "reason": "intent_not_temporally_stable",
            }
        return {
            "enabled": True,
            "confident": True,
            "count": count,
            "window": window,
            "min_matches": min_matches,
            "recent": recent,
            "reason": "stable",
        }

    def _worker_loop(self):
        while not rospy.is_shutdown():
            with self.condition:
                self.condition.wait(0.2)
            with self.lock:
                snapshot = self.pending_snapshot
                self.pending_snapshot = None
                if snapshot is None:
                    continue
                self.worker_busy = True
            worker_start_sec = time.time()
            processing_phase = "visual_render"
            try:
                render_start_sec = time.time()
                row = self._write_visual_prompt(snapshot)
                render_end_sec = time.time()
                processing_phase = "prompt_build"
                prompt_start_sec = time.time()
                with self.lock:
                    self.observation_history.append(row)
                    image_history_paths, include_semantic_map_path = self._prompt_image_paths_for_row_locked(row)
                episode = self._episode_from_row(
                    row,
                    image_history_paths=image_history_paths,
                    include_semantic_map_path=include_semantic_map_path,
                )
                prompt = build_prompt(episode)
                prompt_end_sec = time.time()
                processing_phase = "vlm_backend"
                backend_start_sec = time.time()
                predictions, latencies, batch_latency_sec, early_stopped = self._run_self_consistency_predictions(episode, prompt)
                backend_end_sec = time.time()
                processing_phase = "decision_postprocess"
                votes = Counter(str(p.get("intent_id") or "") for p in predictions if p.get("intent_id"))
                intent_id, vote_count = ("", 0) if not votes else votes.most_common(1)[0]
                agreement = float(vote_count) / float(max(1, self.self_consistency_k))
                reported_model_confidence = max(
                    [float(p.get("confidence") or 0.0) for p in predictions if p.get("intent_id") == intent_id] or [0.0]
                )
                self_consistency_confident = vote_count >= self.agreement_threshold
                online_candidate_id = self._candidate_id_for_grasp_label(row.get("top_goal_label"))
                agrees = bool(intent_id and online_candidate_id and intent_id == online_candidate_id)
                failure_reasons = [
                    str(p.get("reason") or "").strip()
                    for p in predictions
                    if not p.get("intent_id") and str(p.get("reason") or "").strip()
                ]
                decision_ready_sec = time.time()
                with self.lock:
                    stale_reason = self._stale_prediction_reason_locked(row)
                    current_ee_position, current_ee_stamp_sec, pose_drift_m = self._response_motion_locked(row)
                    if stale_reason:
                        self.last_status_reason = "stale_prediction_dropped {}".format(stale_reason)
                        temporal_gate = None
                    else:
                        temporal_gate = self._update_temporal_stability_locked(
                            intent_id,
                            self_consistency_confident,
                            vote_count,
                            agreement,
                        )
                timing = self._timing_payload(
                    row,
                    worker_start_sec,
                    render_start_sec,
                    render_end_sec,
                    prompt_start_sec,
                    prompt_end_sec,
                    backend_start_sec,
                    backend_end_sec,
                    decision_ready_sec,
                    current_ee_position,
                    current_ee_stamp_sec,
                    pose_drift_m,
                )
                if stale_reason:
                    self._write_prediction_log(
                        {
                            "record_type": "prediction_dropped",
                            "timestamp": datetime.fromtimestamp(decision_ready_sec).isoformat(),
                            "request_id": row.get("request_id"),
                            "trigger_reason": row.get("reason"),
                            "trial_key": row.get("trial_key"),
                            "task_type": episode.get("task_type"),
                            "predicted_candidate_id": intent_id,
                            "self_consistency_agreement": vote_count,
                            "self_consistency_confidence": agreement,
                            "confident": bool(self_consistency_confident),
                            "drop_reason": stale_reason,
                            "trajectory_summary": episode.get("trajectory_summary") or {},
                            "candidates": episode.get("candidates") or [],
                            "timing": timing,
                            "observation_snapshot_stamp_sec": timing["observation_snapshot_stamp_sec"],
                            "decision_ready_stamp_sec": timing["decision_ready_stamp_sec"],
                            "latency_sec_observation_to_decision": timing["latency_sec_observation_to_decision"],
                            "pose_drift_during_inference_m": timing["pose_drift_during_inference_m"],
                        }
                    )
                    self.status_pub.publish(
                        String("stale_prediction_dropped reason={}".format(stale_reason))
                    )
                    continue
                confident = bool(self_consistency_confident and temporal_gate.get("confident"))
                result = {
                    "record_type": "prediction",
                    "timestamp": datetime.now().isoformat(),
                    "request_id": row.get("request_id"),
                    "trigger_reason": row.get("reason"),
                    "trial_key": row.get("trial_key"),
                    "task_type": episode.get("task_type"),
                    "image_path": row.get("image_path"),
                    "semantic_map_path": row.get("semantic_map_path"),
                    "composite_image_path": row.get("composite_image_path"),
                    "image_history_paths": image_history_paths,
                    "prompt_image_mode": self.prompt_image_mode,
                    "prompt_style": self.prompt_style,
                    "prompt_geometry_mode": self.prompt_geometry_mode,
                    "prompt": prompt,
                    "candidates": episode.get("candidates") or [],
                    "candidate_generation": row.get("candidate_generation") or {},
                    "trajectory_summary": episode.get("trajectory_summary") or {},
                    "joystick_summary": episode.get("joystick_summary") or {},
                    "task_history": episode.get("task_history") or [],
                    "predicted_candidate_id": intent_id,
                    # CASPER confidence is vote agreement, not the VLM's self-reported score.
                    "model_confidence": agreement,
                    "reported_model_confidence": reported_model_confidence,
                    "self_consistency_agreement": vote_count,
                    "self_consistency_confidence": agreement,
                    "self_consistency_early_stop": bool(early_stopped),
                    "self_consistency_confident": bool(self_consistency_confident),
                    "temporal_stability_enabled": bool(temporal_gate.get("enabled")),
                    "temporal_stability_count": int(temporal_gate.get("count") or 0),
                    "temporal_stability_window": int(temporal_gate.get("window") or 1),
                    "temporal_stability_min_matches": int(temporal_gate.get("min_matches") or 1),
                    "temporal_stability_recent": list(temporal_gate.get("recent") or []),
                    "temporal_bypass_on_unanimous": bool(self.temporal_bypass_on_unanimous),
                    "temporal_bypass_confidence_threshold": float(self.temporal_bypass_confidence_threshold),
                    "confidence_gate_reason": str(temporal_gate.get("reason") or ""),
                    "confident": bool(confident),
                    "top_goal_label": row.get("top_goal_label"),
                    "top_goal_candidate_id": online_candidate_id,
                    "top_probability": row.get("top_probability"),
                    "agrees_with_online": agrees,
                    "latency_sec_total": batch_latency_sec,
                    "latency_sec_wall": batch_latency_sec,
                    "latency_sec_api_sum": sum(latencies),
                    "latency_sec_api_max": max(latencies or [0.0]),
                    "timing": timing,
                    "observation_snapshot_stamp_sec": timing["observation_snapshot_stamp_sec"],
                    "image_capture_stamp_sec": timing["image_capture_stamp_sec"],
                    "decision_ready_stamp_sec": timing["decision_ready_stamp_sec"],
                    "prediction_response_stamp_sec": timing["decision_ready_stamp_sec"],
                    "latency_sec_queue_wait": timing["latency_sec_queue_wait"],
                    "latency_sec_visual_render": timing["latency_sec_visual_render"],
                    "latency_sec_prompt_build": timing["latency_sec_prompt_build"],
                    "latency_sec_backend_wall": timing["latency_sec_backend_wall"],
                    "latency_sec_decision_postprocess": timing["latency_sec_decision_postprocess"],
                    "latency_sec_observation_to_decision": timing["latency_sec_observation_to_decision"],
                    "latency_sec_trigger_to_decision": timing["latency_sec_trigger_to_decision"],
                    "pose_drift_during_inference_m": timing["pose_drift_during_inference_m"],
                    "observation_age_sec": timing["latency_sec_observation_to_decision"],
                    "prediction_failed": not bool(intent_id),
                    "failure_reason": failure_reasons[0] if failure_reasons else "",
                    "raw_predictions": predictions,
                }
                publish_stamp_sec = time.time()
                timing["prediction_publish_stamp_sec"] = publish_stamp_sec
                timing["latency_sec_decision_to_publish"] = max(0.0, publish_stamp_sec - decision_ready_sec)
                timing["latency_sec_end_to_end"] = max(
                    0.0, publish_stamp_sec - float(timing["trigger_requested_stamp_sec"])
                )
                result["prediction_publish_stamp_sec"] = publish_stamp_sec
                result["latency_sec_decision_to_publish"] = timing["latency_sec_decision_to_publish"]
                result["latency_sec_end_to_end"] = timing["latency_sec_end_to_end"]
                with self.lock:
                    if intent_id and confident:
                        self.last_published_prediction = {
                            "request_id": row.get("request_id"),
                            "predicted_candidate_id": intent_id,
                            "prediction_publish_stamp_sec": publish_stamp_sec,
                            "observation_snapshot_stamp_sec": timing["observation_snapshot_stamp_sec"],
                            "trial_key": row.get("trial_key"),
                        }
                self._write_prediction_log(result)
                self.prediction_pub.publish(json.dumps(result, sort_keys=True))
                self.predicted_intent_pub.publish(String(intent_id))
                self.confidence_pub.publish(Float32(agreement))
                self.agreement_pub.publish(Bool(agrees))
                if not intent_id:
                    self.status_pub.publish(
                        String(
                            "prediction_failed latency={:.3f} reason={}".format(
                                batch_latency_sec,
                                result["failure_reason"] or "no valid candidate_id",
                            )
                        )
                    )
                else:
                    self.status_pub.publish(
                        String(
                            "ok confident={} intent={} latency={:.3f} gate={}".format(
                                confident,
                                intent_id,
                                batch_latency_sec,
                                result["confidence_gate_reason"] or "none",
                            )
                        )
                    )
            except Exception as exc:
                error_stamp_sec = time.time()
                snapshot_sec = float(
                    snapshot.get("_snapshot_wall_time_sec") or worker_start_sec
                )
                trigger_sec = float(
                    snapshot.get("_trigger_requested_wall_time_sec") or snapshot_sec
                )
                self._write_prediction_log(
                    {
                        "record_type": "prediction_error",
                        "timestamp": datetime.fromtimestamp(error_stamp_sec).isoformat(),
                        "request_id": snapshot.get("request_id"),
                        "trigger_reason": snapshot.get("reason"),
                        "trial_key": snapshot.get("trial_key"),
                        "processing_phase": processing_phase,
                        "error": str(exc),
                        "observation_snapshot_stamp_sec": snapshot_sec,
                        "error_stamp_sec": error_stamp_sec,
                        "latency_sec_observation_to_error": max(
                            0.0, error_stamp_sec - snapshot_sec
                        ),
                        "latency_sec_trigger_to_error": max(
                            0.0, error_stamp_sec - trigger_sec
                        ),
                    }
                )
                rospy.logwarn("[casper_lite_online] prediction failed: %s", exc)
                self.status_pub.publish(String("prediction_failed: {}".format(exc)))
            finally:
                deferred_reason = ""
                deferred_requested_wall_sec = None
                with self.lock:
                    self.worker_busy = False
                    if self.queue_latest_when_busy and self.deferred_trigger_reason:
                        deferred_reason = self.deferred_trigger_reason
                        deferred_requested_wall_sec = self.deferred_trigger_requested_wall_sec
                        self.deferred_trigger_reason = ""
                        self.deferred_trigger_requested_wall_sec = None
                if deferred_reason and not rospy.is_shutdown():
                    self._trigger(
                        "deferred_{}".format(deferred_reason),
                        requested_wall_sec=deferred_requested_wall_sec,
                    )

    def _write_prediction_log(self, result):
        if self.log_handle is None:
            return
        with self.log_lock:
            self.log_handle.write(json.dumps(result, sort_keys=True) + "\n")
            self.log_handle.flush()

    def _shutdown(self):
        if self.log_handle is not None:
            try:
                with self.log_lock:
                    self.log_handle.flush()
                    self.log_handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    CasperLiteOnlineNode()
    rospy.spin()
