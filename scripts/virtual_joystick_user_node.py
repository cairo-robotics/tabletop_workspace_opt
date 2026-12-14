#!/usr/bin/env python3
"""Scripted ROS virtual user for the existing X-confirm grasp pipeline."""

import math
import os
import sys

import rospy
from geometry_msgs.msg import PoseStamped
from intera_core_msgs.msg import EndpointState
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, String

PROJECT_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, PROJECT_SRC)
from shared_autonomy.virtual_user_state_machine import VirtualUserStateMachine


class VirtualJoystickUserNode:
    def __init__(self):
        rospy.init_node("virtual_joystick_user")
        self.target_candidate_id = str(rospy.get_param("~target_candidate_id")).strip()
        self.axis_scale = float(rospy.get_param("~axis_scale", 0.75))
        self.adjust_axis_x = float(rospy.get_param("~adjust_axis_x", 0.20))
        self.adjust_axis_y = float(rospy.get_param("~adjust_axis_y", 0.0))
        self.publish_rate_hz = float(rospy.get_param("~publish_rate_hz", 30.0))
        self.goal_xy_tolerance_m = float(rospy.get_param("~goal_xy_tolerance_m", 0.02))
        self.machine = VirtualUserStateMachine(
            commit_delay_sec=rospy.get_param("~commit_delay_sec", 1.8),
            adjustment_sec=rospy.get_param("~adjustment_sec", 0.6),
            pregrasp_confirm_delay_sec=rospy.get_param("~pregrasp_confirm_delay_sec", 2.32),
            button_pulse_sec=rospy.get_param("~button_pulse_sec", 0.12),
        )
        self.execution_state = ""
        self.top_goal = ""
        self.selection_ready = False
        self.ee_xy = None
        self.target_xy = None
        joy_topic = rospy.get_param("~joy_topic", "joy")
        self.publisher = rospy.Publisher(joy_topic, Joy, queue_size=10)
        rospy.Subscriber(rospy.get_param("~execution_state_topic", "/intent_inference/execution_state"),
                         String, lambda msg: setattr(self, "execution_state", msg.data), queue_size=10)
        rospy.Subscriber(rospy.get_param("~top_goal_topic", "/apriltag_intent_inference/top_goal"),
                         String, lambda msg: setattr(self, "top_goal", msg.data), queue_size=10)
        rospy.Subscriber(rospy.get_param("~selection_ready_topic", "/intent_inference/selection_ready"),
                         Bool, lambda msg: setattr(self, "selection_ready", bool(msg.data)), queue_size=10)
        rospy.Subscriber(rospy.get_param("~endpoint_topic", "/robot/limb/right/endpoint_state"),
                         EndpointState, self._endpoint_cb, queue_size=10)
        rospy.Subscriber(rospy.get_param("~target_pose_topic"), PoseStamped,
                         self._target_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / self.publish_rate_hz), self._tick)
        rospy.loginfo("[virtual_user] target=%s publishing=%s", self.target_candidate_id, joy_topic)

    def _endpoint_cb(self, msg):
        self.ee_xy = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _target_cb(self, msg):
        self.target_xy = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _intent_axes(self):
        if self.ee_xy is None or self.target_xy is None:
            return 0.0, 0.0
        dx = self.target_xy[0] - self.ee_xy[0]
        dy = self.target_xy[1] - self.ee_xy[1]
        norm = math.hypot(dx, dy)
        if norm <= self.goal_xy_tolerance_m:
            return 0.0, 0.0
        # joystick_teleop maps axes[1] -> world x and axes[0] -> world y.
        return self.axis_scale * dy / norm, self.axis_scale * dx / norm

    def _tick(self, _event):
        output = self.machine.update(
            rospy.Time.now().to_sec(), self.execution_state, self.selection_ready,
            str(self.top_goal).strip() == self.target_candidate_id,
        )
        msg = Joy()
        msg.header.stamp = rospy.Time.now()
        msg.axes = [0.0] * 8
        msg.buttons = [0] * 11
        if output["drive_intent"]:
            msg.axes[0], msg.axes[1] = self._intent_axes()
        elif output["adjust_pregrasp"]:
            msg.axes[0] = self.adjust_axis_y
            msg.axes[1] = self.adjust_axis_x
        if output["button_x"]:
            msg.buttons[2] = 1
        self.publisher.publish(msg)
        rospy.loginfo_throttle(
            2.0,
            "[virtual_user] phase=%s exec=%s ready=%s top=%s match=%s "
            "have_ee=%s have_target=%s joy_xy=(%.2f,%.2f) x=%d",
            output["phase"],
            self.execution_state or "<none>",
            self.selection_ready,
            self.top_goal or "<none>",
            str(self.top_goal).strip() == self.target_candidate_id,
            self.ee_xy is not None,
            self.target_xy is not None,
            msg.axes[1],
            msg.axes[0],
            msg.buttons[2],
        )


if __name__ == "__main__":
    VirtualJoystickUserNode()
    rospy.spin()
