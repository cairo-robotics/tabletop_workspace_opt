#!/usr/bin/env python3
"""Validate a manually labeled sandwich layout before a physical trial."""

import json
import math
import os
import threading

import numpy as np
import rospy
import yaml
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2DArray


def circular_start_points(center, radius_m, samples):
    center = np.asarray(center, dtype=np.float64)
    if radius_m <= 0.0 or samples <= 0:
        return [center.copy()]
    points = [center.copy()]
    boundary_count = max(8, int(math.ceil(samples * 0.6)))
    interior_count = max(0, int(samples) - boundary_count)
    for index in range(boundary_count):
        theta = 2.0 * math.pi * float(index) / float(boundary_count)
        points.append(center + radius_m * np.array([math.cos(theta), math.sin(theta)]))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(interior_count):
        fraction = math.sqrt(float(index + 1) / float(interior_count + 1))
        theta = golden_angle * float(index)
        points.append(center + radius_m * fraction * np.array([math.cos(theta), math.sin(theta)]))
    return points


def approach_geometry(positions, start_points):
    positions = np.asarray(positions, dtype=np.float64)
    min_angle = math.pi
    min_corridor = float("inf")
    angle_pair = None
    corridor_pair = None
    for start_index, start in enumerate(start_points):
        start = np.asarray(start, dtype=np.float64)
        offsets = positions - start
        directions = offsets / np.maximum(np.linalg.norm(offsets, axis=1)[:, None], 1e-9)
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                angle = math.acos(float(np.clip(directions[i] @ directions[j], -1.0, 1.0)))
                if angle < min_angle:
                    min_angle = angle
                    angle_pair = (start_index, i, j)
        for i, target in enumerate(positions):
            segment = target - start
            segment_sq = float(segment @ segment)
            for j, obstacle in enumerate(positions):
                if i == j:
                    continue
                fraction = 0.0 if segment_sq <= 1e-12 else float(
                    np.clip(((obstacle - start) @ segment) / segment_sq, 0.0, 1.0)
                )
                closest = start + fraction * segment
                distance = float(np.linalg.norm(obstacle - closest))
                if distance < min_corridor:
                    min_corridor = distance
                    corridor_pair = (start_index, i, j)
    return {
        "min_angle_deg": math.degrees(min_angle),
        "angle_pair": angle_pair,
        "min_corridor_m": min_corridor,
        "corridor_pair": corridor_pair,
    }


class SandwichLayoutValidatorNode:
    def __init__(self):
        self.lock = threading.RLock()
        self.target_layout_json = os.path.abspath(os.path.expanduser(str(
            rospy.get_param("~target_layout_json")
        )))
        self.target_layout_key = str(rospy.get_param("~target_layout_key", "optimized_positions"))
        self.manual_label_yaml = os.path.abspath(os.path.expanduser(str(
            rospy.get_param("~manual_label_yaml")
        )))
        self.candidates_topic = str(rospy.get_param(
            "~candidates_topic", "/hybrid_grasp_registry/detections"
        ))
        self.plate_candidate_id = str(rospy.get_param("~plate_candidate_id", "9"))
        self.max_position_error_m = float(rospy.get_param("~max_position_error_m", 0.03))
        self.min_angle_deg = float(rospy.get_param("~min_angle_deg", 9.0))
        self.min_corridor_m = float(rospy.get_param("~min_corridor_m", 0.04))
        self.start_region_radius_m = float(rospy.get_param("~start_region_radius_m", 0.075))
        self.start_region_samples = int(rospy.get_param("~start_region_samples", 16))
        self.required_ids = [
            value.strip() for value in str(rospy.get_param(
                "~required_candidate_ids", "30,31,32,33,34,35,36"
            )).split(",") if value.strip()
        ]
        self.plate_xy = None
        self.target = self._load_target()
        self.status_pub = rospy.Publisher("~status", String, queue_size=1, latch=True)
        self.valid_pub = rospy.Publisher("~valid", Bool, queue_size=1, latch=True)
        rospy.Subscriber(self.candidates_topic, Detection2DArray, self._candidates_cb, queue_size=1)
        self.timer = rospy.Timer(rospy.Duration(0.5), self._timer_cb)
        rospy.loginfo(
            "[sandwich_layout_validator] target=%s labels=%s",
            self.target_layout_json,
            self.manual_label_yaml,
        )

    def _load_target(self):
        with open(self.target_layout_json, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        entries = payload.get(self.target_layout_key) or {}
        positions = {}
        names = {}
        for candidate_id in self.required_ids:
            entry = entries.get(candidate_id)
            if not isinstance(entry, dict) or len(entry.get("xy", [])) < 2:
                raise RuntimeError("target layout missing candidate {}".format(candidate_id))
            positions[candidate_id] = np.asarray(entry["xy"][:2], dtype=np.float64)
            names[candidate_id] = str(entry.get("object_name") or candidate_id)
        plate_xy = np.asarray(payload.get("plate_xy", []), dtype=np.float64)
        if plate_xy.size < 2:
            raise RuntimeError("target layout has no plate_xy")
        return {"positions": positions, "names": names, "plate_xy": plate_xy[:2]}

    def _load_actual(self):
        if not os.path.exists(self.manual_label_yaml):
            return {}
        with open(self.manual_label_yaml, "r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        objects = payload.get("objects") if isinstance(payload, dict) else {}
        result = {}
        for candidate_id, entry in (objects or {}).items():
            xy = entry.get("center_xy") if isinstance(entry, dict) else None
            if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                result[str(candidate_id)] = np.asarray(xy[:2], dtype=np.float64)
        return result

    def _candidates_cb(self, msg):
        for detection in msg.detections:
            if not detection.results:
                continue
            hypothesis = detection.results[0]
            if str(int(hypothesis.id)) != self.plate_candidate_id:
                continue
            position = hypothesis.pose.pose.position
            with self.lock:
                self.plate_xy = np.asarray([float(position.x), float(position.y)], dtype=np.float64)
            break

    def _evaluate(self):
        actual = self._load_actual()
        missing = [candidate_id for candidate_id in self.required_ids if candidate_id not in actual]
        with self.lock:
            plate_xy = None if self.plate_xy is None else self.plate_xy.copy()
        if missing or plate_xy is None:
            return {
                "valid": False,
                "ready": False,
                "reason": "missing_inputs",
                "missing_candidate_ids": missing,
                "plate_ready": plate_xy is not None,
            }

        translation = plate_xy - self.target["plate_xy"]
        expected = {
            candidate_id: self.target["positions"][candidate_id] + translation
            for candidate_id in self.required_ids
        }
        errors = {
            candidate_id: float(np.linalg.norm(actual[candidate_id] - expected[candidate_id]))
            for candidate_id in self.required_ids
        }
        positions = np.asarray([actual[candidate_id] for candidate_id in self.required_ids])
        starts = circular_start_points(plate_xy, self.start_region_radius_m, self.start_region_samples)
        geometry = approach_geometry(positions, starts)
        angle_pair = geometry.pop("angle_pair")
        corridor_pair = geometry.pop("corridor_pair")
        if angle_pair is not None:
            geometry["angle_pair"] = {
                "start_index": angle_pair[0],
                "candidate_ids": [self.required_ids[angle_pair[1]], self.required_ids[angle_pair[2]]],
            }
        if corridor_pair is not None:
            geometry["corridor_pair"] = {
                "start_index": corridor_pair[0],
                "target_id": self.required_ids[corridor_pair[1]],
                "obstacle_id": self.required_ids[corridor_pair[2]],
            }
        position_ok = max(errors.values()) <= self.max_position_error_m
        angle_ok = geometry["min_angle_deg"] >= self.min_angle_deg
        corridor_ok = geometry["min_corridor_m"] >= self.min_corridor_m
        valid = bool(position_ok and angle_ok and corridor_ok)
        return {
            "valid": valid,
            "ready": True,
            "reason": "pass" if valid else "geometry_mismatch",
            "plate_xy": plate_xy.tolist(),
            "target_translation_xy": translation.tolist(),
            "max_position_error_m": max(errors.values()),
            "position_tolerance_m": self.max_position_error_m,
            "position_errors_m": errors,
            "position_ok": position_ok,
            "min_angle_deg": geometry["min_angle_deg"],
            "angle_threshold_deg": self.min_angle_deg,
            "angle_pair": geometry.get("angle_pair"),
            "angle_ok": angle_ok,
            "min_corridor_m": geometry["min_corridor_m"],
            "corridor_threshold_m": self.min_corridor_m,
            "corridor_pair": geometry.get("corridor_pair"),
            "corridor_ok": corridor_ok,
        }

    def _timer_cb(self, _event):
        try:
            result = self._evaluate()
        except Exception as exc:
            result = {"valid": False, "ready": False, "reason": "error: {}".format(exc)}
        self.valid_pub.publish(Bool(bool(result.get("valid"))))
        self.status_pub.publish(String(data=json.dumps(result, sort_keys=True)))


if __name__ == "__main__":
    rospy.init_node("sandwich_layout_validator")
    SandwichLayoutValidatorNode()
    rospy.spin()
