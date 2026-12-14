#!/usr/bin/python3
"""Joystick Teleoperation Node

Maps joystick axes/buttons to end-effector Cartesian velocity commands and
gripper open/close actions. Publishes smoothed velocity goals for RelaxedIK.
"""

import argparse
import json
import rospy
import intera_interface
import intera_external_devices
from geometry_msgs.msg import Pose, Twist
from intera_core_msgs.msg import EndpointState
from relaxed_ik_ros1.msg import EEPoseGoals, EEVelGoals
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float32MultiArray, String
from intera_interface import CHECK_VERSION, RobotEnable
import rospkg
import roslib
import sys
import os
roslib.load_manifest('relaxed_ik_ros1')
pkg_path = rospkg.RosPack().get_path('relaxed_ik_ros1')
sys.path.insert(0, os.path.join(pkg_path, 'scripts')) 
from robot import Robot

def apply_deadzone(val, threshold=0.1):
    """Filter joystick noise."""
    return val if abs(val) > threshold else 0.0

def cubic_scale(value, max_val):
    """Cubic scaling for fine control near center."""
    return (value ** 3) * max_val

def parse_bool_param(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)

class JoystickInput:
    def __init__(self, limb):
        # Robot setup
        self.robot = Robot(rospy.get_param('setting_file_path'))
        self.ee_vel_goals_pub = rospy.Publisher('relaxed_ik/ee_vel_goals', EEVelGoals, queue_size=5)
        self.ee_pose_goals_pub = rospy.Publisher('relaxed_ik/ee_pose_goals', EEPoseGoals, queue_size=1)

        # Velocity parameters
        self.max_lin_vel = 0.01  # m/s
        self.max_ang_vel = 0.01  # rad/s
        self.alpha = 0.2         # smoothing factor
        self.enable_teleop_z_limit = parse_bool_param(rospy.get_param("~enable_teleop_z_limit", False))
        self.teleop_min_ee_z = float(rospy.get_param("~teleop_min_ee_z", 0.08))
        self.z_limit_soft_margin_m = max(0.0, float(rospy.get_param("~z_limit_soft_margin_m", 0.005)))
        self.enable_pomdp_assist_velocity = parse_bool_param(
            rospy.get_param("~enable_pomdp_assist_velocity", False)
        )
        self.pomdp_assist_action_topic = str(
            rospy.get_param("~pomdp_assist_action_topic", "/pomdp/assisted_action_xyz")
        ).strip()
        self.pomdp_assist_active_topic = str(
            rospy.get_param("~pomdp_assist_active_topic", "/pomdp/assist_active")
        ).strip()
        self.pomdp_assist_max_age_sec = float(rospy.get_param("~pomdp_assist_max_age_sec", 0.35))
        self.pomdp_assist_horizon_sec = max(1e-3, float(rospy.get_param("~pomdp_assist_horizon_sec", 1.0)))
        self.pomdp_assist_velocity_gain = float(rospy.get_param("~pomdp_assist_velocity_gain", 1.0))
        self.pomdp_assist_max_linear_mps = max(
            0.0,
            float(rospy.get_param("~pomdp_assist_max_linear_mps", 0.008)),
        )
        self.ik_safety_status_topic = str(
            rospy.get_param(
                "~ik_safety_status_topic",
                "/joint_velocity_controller/safety_status",
            )
        ).strip()
        self.ik_resync_pose_publish_count = max(
            1, int(rospy.get_param("~ik_resync_pose_publish_count", 8))
        )

        # State
        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]
        self.smoothed_linear = [0.0, 0.0, 0.0]
        self.smoothed_angular = [0.0, 0.0, 0.0]
        self.paused = False
        self.latest_endpoint_pose = None
        self.latest_pomdp_assist = [0.0, 0.0, 0.0]
        self.latest_pomdp_assist_time = 0.0
        self.pomdp_assist_active = False
        # Do not let the first zero-velocity command preserve RelaxedIK's
        # configured startup pose when the physical arm starts elsewhere.
        self.reanchor_goal_on_resume = True
        self.reanchor_pose_cycles_remaining = self.ik_resync_pose_publish_count

        self.limb = limb
        self.gripper = None
        try:
            self.gripper = intera_interface.Gripper(limb + '_gripper')
            self.gripper.set_dead_zone(0.001)
        except:
            rospy.loginfo("Could not detect a connected electric gripper.")

        # Subscribers
        rospy.Subscriber("joy", Joy, self.joy_callback)
        rospy.Subscriber(
            rospy.get_param("~end_effector_topic", "/robot/limb/right/endpoint_state"),
            EndpointState,
            self.endpoint_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~pause_topic", "/shared_autonomy/home_motion_active"),
            Bool,
            self.pause_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            self.ik_safety_status_topic,
            String,
            self.ik_safety_status_callback,
            queue_size=1,
        )
        if self.enable_pomdp_assist_velocity:
            rospy.Subscriber(
                self.pomdp_assist_action_topic,
                Float32MultiArray,
                self.pomdp_assist_callback,
                queue_size=1,
            )
            rospy.Subscriber(
                self.pomdp_assist_active_topic,
                Bool,
                self.pomdp_assist_active_callback,
                queue_size=1,
            )
        rospy.Timer(rospy.Duration(0.033), self.timer_callback)  # ~30 Hz

    def endpoint_callback(self, msg):
        self.latest_endpoint_pose = msg.pose

    def pomdp_assist_callback(self, msg):
        data = list(msg.data)
        if len(data) < 3:
            return
        self.latest_pomdp_assist = [float(data[0]), float(data[1]), float(data[2])]
        self.latest_pomdp_assist_time = rospy.Time.now().to_sec()

    def pomdp_assist_active_callback(self, msg):
        self.pomdp_assist_active = bool(msg.data)

    def _set_motion_pause_state(self, paused, on_resume_reanchor):
        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]
        self.smoothed_linear = [0.0, 0.0, 0.0]
        self.smoothed_angular = [0.0, 0.0, 0.0]
        self.reanchor_goal_on_resume = bool(on_resume_reanchor) and not paused
        self.reanchor_pose_cycles_remaining = (
            self.ik_resync_pose_publish_count if self.reanchor_goal_on_resume else 0
        )

    def pause_callback(self, msg):
        was_paused = self.paused
        self.paused = bool(msg.data)
        if self.paused:
            self._set_motion_pause_state(paused=True, on_resume_reanchor=False)
        elif was_paused:
            self._set_motion_pause_state(paused=False, on_resume_reanchor=True)

    def ik_safety_status_callback(self, msg):
        """Re-anchor Cartesian integration after a recoverable IK discontinuity."""
        try:
            payload = json.loads(str(msg.data))
        except (TypeError, ValueError):
            return
        if str(payload.get("event") or "") != "ik_target_resync":
            return
        if self.reanchor_goal_on_resume:
            return

        # The joint controller has already reseeded RelaxedIK with the physical
        # joint state. Reset its Cartesian integration origin on the next timer
        # cycle before accepting any more velocity commands.
        self._set_motion_pause_state(paused=False, on_resume_reanchor=True)
        rospy.logwarn_throttle(
            1.0,
            "[joystick_teleop] re-anchoring Cartesian goal after IK target resync",
        )

    def _publish_current_pose_goal(self):
        if self.latest_endpoint_pose is None:
            return False
        msg = EEPoseGoals()
        pose = Pose()
        pose.position.x = float(self.latest_endpoint_pose.position.x)
        pose.position.y = float(self.latest_endpoint_pose.position.y)
        pose.position.z = float(self.latest_endpoint_pose.position.z)
        pose.orientation.x = float(self.latest_endpoint_pose.orientation.x)
        pose.orientation.y = float(self.latest_endpoint_pose.orientation.y)
        pose.orientation.z = float(self.latest_endpoint_pose.orientation.z)
        pose.orientation.w = float(self.latest_endpoint_pose.orientation.w)
        msg.ee_poses.append(pose)
        msg.tolerances.append(Twist())
        self.ee_pose_goals_pub.publish(msg)
        return True

    def _limit_downward_z_velocity(self, z_vel):
        if not self.enable_teleop_z_limit or self.latest_endpoint_pose is None or z_vel >= 0.0:
            return z_vel

        current_z = float(self.latest_endpoint_pose.position.z)
        if current_z <= self.teleop_min_ee_z:
            rospy.logwarn_throttle(
                1.0,
                "Joystick teleop Z floor active: current_z=%.3f <= teleop_min_ee_z=%.3f",
                current_z,
                self.teleop_min_ee_z,
            )
            return 0.0

        if self.z_limit_soft_margin_m > 0.0 and current_z < self.teleop_min_ee_z + self.z_limit_soft_margin_m:
            scale = max(0.0, min(1.0, (current_z - self.teleop_min_ee_z) / self.z_limit_soft_margin_m))
            rospy.logwarn_throttle(
                1.0,
                "Joystick teleop Z floor slowing descent: current_z=%.3f teleop_min_ee_z=%.3f scale=%.2f",
                current_z,
                self.teleop_min_ee_z,
                scale,
            )
            return z_vel * scale

        return z_vel

    def _clip_linear_velocity(self, linear):
        norm = sum(float(v) * float(v) for v in linear) ** 0.5
        if norm <= self.max_lin_vel or norm <= 1e-9:
            return list(linear)
        scale = self.max_lin_vel / norm
        return [float(v) * scale for v in linear]

    def _fresh_pomdp_assist_velocity(self):
        if not self.enable_pomdp_assist_velocity or not self.pomdp_assist_active:
            return None
        # QMDP assists an active planar user command; it must not initiate
        # motion while the user has released the stick.
        if (float(self.linear[0]) ** 2 + float(self.linear[1]) ** 2) ** 0.5 <= 1e-6:
            return None
        age = rospy.Time.now().to_sec() - float(self.latest_pomdp_assist_time)
        if age < 0.0 or age > self.pomdp_assist_max_age_sec:
            return None
        velocity = [
            self.pomdp_assist_velocity_gain * float(v) / self.pomdp_assist_horizon_sec
            for v in self.latest_pomdp_assist
        ]
        norm = sum(float(v) * float(v) for v in velocity) ** 0.5
        if norm > self.pomdp_assist_max_linear_mps > 0.0:
            scale = self.pomdp_assist_max_linear_mps / norm
            velocity = [float(v) * scale for v in velocity]
        velocity[2] = self._limit_downward_z_velocity(velocity[2])
        return velocity

    def joy_callback(self, joy_msg):
        """Map joystick input to end-effector velocities with LT modifier for yaw."""
        if self.paused:
            return
        # Check LT pressed
        lt_pressed = joy_msg.axes[2] < 0.0

        # Linear velocities (left stick)
        self.linear[0] = apply_deadzone(joy_msg.axes[1]) * self.max_lin_vel  # forward/back
        self.linear[1] = apply_deadzone(joy_msg.axes[0]) * self.max_lin_vel  # left/right
        self.linear[2] = self._limit_downward_z_velocity(
            apply_deadzone(joy_msg.axes[4]) * self.max_lin_vel
        )  # up/down

        # Angular velocities
        if lt_pressed:
            # LT pressed → right stick horizontal controls yaw
            roll_input = 0.0
            pitch_input = 0.0
            yaw_input = apply_deadzone(joy_msg.axes[3])
        else:
            # Normal: right stick controls roll/pitch
            roll_input = apply_deadzone(joy_msg.axes[3])
            pitch_input = apply_deadzone(joy_msg.axes[4])
            yaw_input = 0.0

        # Cubic scaling
        self.angular[0] = cubic_scale(roll_input, self.max_ang_vel)
        self.angular[1] = cubic_scale(pitch_input, self.max_ang_vel)
        self.angular[2] = cubic_scale(yaw_input, self.max_ang_vel)

        # Gripper control
        if joy_msg.buttons[0] and self.gripper:  # close
            self.gripper.close()
        elif joy_msg.buttons[1] and self.gripper:  # open
            self.gripper.open()

    def timer_callback(self, event):
        """Publish smoothed EE velocities."""
        msg = EEVelGoals()

        if self.paused:
            # The arm may be moving through Intera directly (for example Send
            # Home). Publishing zero Cartesian velocity here would make
            # RelaxedIK keep solving for its stale pre-pause pose.
            return

        if self.reanchor_goal_on_resume:
            if self._publish_current_pose_goal():
                self.reanchor_pose_cycles_remaining -= 1
                if self.reanchor_pose_cycles_remaining <= 0:
                    self.reanchor_goal_on_resume = False
            # Keep pose and velocity commands in separate timer cycles so the
            # pose re-anchor is processed before velocity integration resumes.
            return

        assist_linear = self._fresh_pomdp_assist_velocity()
        if assist_linear is None:
            target_linear = self._clip_linear_velocity(self.linear)
        else:
            # QMDP supplies the complete planar command. Preserve direct user
            # control of height; QMDP never controls descent in this setup.
            target_linear = self._clip_linear_velocity(
                [assist_linear[0], assist_linear[1], self.linear[2]]
            )
        target_linear[2] = self._limit_downward_z_velocity(target_linear[2])

        # Smoothing
        for i in range(3):
            self.smoothed_linear[i] = (1 - self.alpha) * self.smoothed_linear[i] + self.alpha * target_linear[i]
            self.smoothed_angular[i] = (1 - self.alpha) * self.smoothed_angular[i] + self.alpha * self.angular[i]
        self.smoothed_linear[2] = self._limit_downward_z_velocity(self.smoothed_linear[2])

        # Build message
        for _ in range(self.robot.num_chain):
            twist = Twist()
            twist.linear.x, twist.linear.y, twist.linear.z = self.smoothed_linear
            twist.angular.x, twist.angular.y, twist.angular.z = self.smoothed_angular
            msg.ee_vels.append(twist)
            msg.tolerances.append(Twist())

        self.ee_vel_goals_pub.publish(msg)

def main():
    rospy.init_node("joystick_control_node")

    parser = argparse.ArgumentParser(description="Sawyer Joystick Teleop with LT-based yaw control")
    parser.add_argument('-j', '--joystick', required=True, choices=['xbox', 'logitech', 'ps3'], help='Joystick type')
    parser.add_argument("-l", "--limb", dest="limb", default="right", choices=['right', 'left'], help="Limb to control")
    args = parser.parse_args(rospy.myargv()[1:])

    # Setup joystick
    if args.joystick == 'xbox':
        joystick = intera_external_devices.joystick.XboxController()
    elif args.joystick == 'logitech':
        joystick = intera_external_devices.joystick.LogitechController()
    elif args.joystick == 'ps3':
        joystick = intera_external_devices.joystick.PS3Controller()

    # Enable robot
    rs = RobotEnable(CHECK_VERSION)
    rs.enable()

    # Start teleop
    JoystickInput(args.limb)
    rospy.spin()


if __name__ == '__main__':
    main()
