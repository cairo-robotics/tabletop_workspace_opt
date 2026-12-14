#!/usr/bin/env python3

import time
import threading
import json
import math
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
import intera_interface
from intera_interface import CHECK_VERSION


FALLBACK_JOINT_LIMITS = {
    "right_j0": (-3.0503, 3.0503),
    "right_j1": (-3.8095, 2.2736),
    "right_j2": (-3.0426, 3.0426),
    "right_j3": (-3.0439, 3.0439),
    "right_j4": (-2.9761, 2.9761),
    "right_j5": (-2.9761, 2.9761),
    "right_j6": (-4.7124, 4.7124),
}

AUTONOMOUS_STATES = {
    "exec_pregrasp",
    "exec_grasp",
    "retreat_before_pregrasp",
    "visual_align",
}

def _name_map(msg):
    if msg.name and len(msg.name) == len(msg.position):
        return dict(zip(msg.name, msg.position))
    return None

class JointVelController(object):
    def __init__(self):
        # -------- Params --------
        self.arm         = rospy.get_param("~arm", "right")
        self.ik_topic    = rospy.get_param("~ik_topic", "/relaxed_ik/joint_angle_solutions")
        self.rate_hz     = float(rospy.get_param("~rate_hz", 200.0))
        self.kp          = float(rospy.get_param("~kp", 2.0))    
        self.kd          = float(rospy.get_param("~kd", 0.1))
        self.max_abs_vel = float(rospy.get_param("~max_abs_vel", 0.5))      # rad/s
        self.pos_tol     = float(rospy.get_param("~pos_tol", 0.01))         # rad per joint
        self.settle_time = float(rospy.get_param("~settle_time", 0.05))     # sec within tol to declare done
        self.enable_on_start = bool(rospy.get_param("~enable_on_start", True))
        self.dry_run     = bool(rospy.get_param("~dry_run", False))
        self.log_v_cmd   = bool(rospy.get_param("~log_v_cmd", True))
        self.log_v_cmd_period_sec = float(rospy.get_param("~log_v_cmd_period_sec", 0.2))
        self.pause_topic = str(rospy.get_param("~pause_topic", "/shared_autonomy/home_motion_active")).strip()
        self.execution_state_topic = str(
            rospy.get_param("~execution_state_topic", "/intent_inference/execution_state")
        ).strip()
        self.study_event_topic = str(
            rospy.get_param("~study_event_topic", "/user_study/events")
        ).strip()
        self.relaxed_ik_reset_topic = str(
            rospy.get_param("~relaxed_ik_reset_topic", "/relaxed_ik/reset")
        ).strip()
        self.max_target_step_rad = float(rospy.get_param("~max_target_step_rad", 0.45))
        self.max_target_l2_rad = float(rospy.get_param("~max_target_l2_rad", 0.80))
        self.joint_limit_margin_rad = float(rospy.get_param("~joint_limit_margin_rad", 0.10))
        self.max_autonomous_joint_excursion_rad = float(
            rospy.get_param("~max_autonomous_joint_excursion_rad", 1.40)
        )
        self.max_autonomous_joint_excursion_l2_rad = float(
            rospy.get_param("~max_autonomous_joint_excursion_l2_rad", 2.40)
        )
        self.max_accel_rad_s2 = float(rospy.get_param("~max_accel_rad_s2", 1.5))
        self.safety_event_cooldown_sec = float(
            rospy.get_param("~safety_event_cooldown_sec", 1.0)
        )
        self.teleop_resync_quiet_sec = max(
            0.0, float(rospy.get_param("~teleop_resync_quiet_sec", 0.25))
        )
        self.startup_reset_count = max(
            1, int(rospy.get_param("~startup_reset_count", 5))
        )

        # -------- Enable & interfaces --------
        rospy.loginfo("Initializing Sawyer…")
        self.enabler = intera_interface.RobotEnable(CHECK_VERSION)
        if self.enable_on_start and not self.dry_run:
            self.enabler.enable()

        self.limb = intera_interface.Limb(self.arm)
        self.joint_names = self.limb.joint_names()
        rospy.loginfo("Controlling joints: %s", self.joint_names)
        self.joint_limits = self._load_joint_limits()

        # -------- Controller state --------
        self.lock = threading.Lock()
        self.active = False                 # true while pursuing current target
        self.paused = False
        self.target = {j: 0.0 for j in self.joint_names}
        self.prev_err = {j: 0.0 for j in self.joint_names}
        self.prev_t = None
        self.settle_start = None            # time when all joints first within tol
        self.prev_v_cmd = {j: 0.0 for j in self.joint_names}
        self.execution_state = ""
        self.autonomy_reference = None
        self.safety_latched = False
        self.last_safety_event_time = 0.0
        self.teleop_resync_until = 0.0
        self.startup_resets_remaining = self.startup_reset_count
        self.startup_accept_after = float("inf")

        # -------- Subscriber & loop --------
        self.sub = rospy.Subscriber(self.ik_topic, JointState, self._target_cb, queue_size=1)
        self.pause_sub = rospy.Subscriber(self.pause_topic, Bool, self._pause_cb, queue_size=1)
        self.execution_state_sub = rospy.Subscriber(
            self.execution_state_topic, String, self._execution_state_cb, queue_size=1
        )
        self.safety_status_pub = rospy.Publisher("~safety_status", String, queue_size=10)
        self.study_event_pub = rospy.Publisher(self.study_event_topic, String, queue_size=20)
        self.relaxed_ik_reset_pub = rospy.Publisher(
            self.relaxed_ik_reset_topic, JointState, queue_size=1
        )
        self.startup_reset_timer = rospy.Timer(
            rospy.Duration(0.1), self._startup_reset_cb
        )
        self.dt_nom = 1.0 / self.rate_hz
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        rospy.loginfo("Single-target PD velocity controller running at %.1f Hz", self.rate_hz)

    def _publish_current_joint_reset(self):
        current = self.limb.joint_angles()
        reset_msg = JointState()
        reset_msg.header.stamp = rospy.Time.now()
        reset_msg.name = list(self.joint_names)
        reset_msg.position = [float(current[joint]) for joint in self.joint_names]
        self.relaxed_ik_reset_pub.publish(reset_msg)

    def _startup_reset_cb(self, _event):
        if self.startup_resets_remaining <= 0:
            self.startup_reset_timer.shutdown()
            return
        if self.relaxed_ik_reset_pub.get_num_connections() <= 0:
            return
        self._publish_current_joint_reset()
        self.startup_resets_remaining -= 1
        if self.startup_resets_remaining <= 0:
            self.startup_accept_after = time.time() + 0.2
            rospy.loginfo(
                "[joint_velocity_controller] RelaxedIK synchronized to current joints"
            )

    def _load_joint_limits(self):
        limits = dict(FALLBACK_JOINT_LIMITS)
        try:
            interface = intera_interface.JointLimits()
            lower = interface.joint_position_lower_limits()
            upper = interface.joint_position_upper_limits()
            for joint in self.joint_names:
                if joint in lower and joint in upper:
                    limits[joint] = (float(lower[joint]), float(upper[joint]))
        except Exception as exc:
            rospy.logwarn(
                "[joint_velocity_controller] using fallback joint limits: %s", exc
            )
        return limits

    def _execution_state_cb(self, msg):
        state = str(msg.data).strip().lower()
        entering_autonomy = (
            state in AUTONOMOUS_STATES and self.execution_state not in AUTONOMOUS_STATES
        )
        self.execution_state = state
        if entering_autonomy:
            self.autonomy_reference = self.limb.joint_angles()
        elif state not in AUTONOMOUS_STATES:
            self.autonomy_reference = None
            self.safety_latched = False

    def _nearest_safe_equivalent(self, joint, raw_target, current):
        lower, upper = self.joint_limits[joint]
        lower += self.joint_limit_margin_rad
        upper -= self.joint_limit_margin_rad
        candidates = [
            raw_target + 2.0 * math.pi * turns
            for turns in range(-2, 3)
            if lower <= raw_target + 2.0 * math.pi * turns <= upper
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda value: abs(value - current))

    def _validate_target(self, proposed, current):
        normalized = {}
        deltas = []
        autonomy_deltas = []
        for joint in self.joint_names:
            value = self._nearest_safe_equivalent(
                joint, float(proposed[joint]), float(current[joint])
            )
            if value is None:
                return None, "joint_limit", {"joint": joint, "target": proposed[joint]}
            delta = value - float(current[joint])
            normalized[joint] = value
            deltas.append(delta)
            if self.autonomy_reference is not None:
                autonomy_deltas.append(value - float(self.autonomy_reference[joint]))

        max_delta = max(abs(value) for value in deltas)
        l2_delta = math.sqrt(sum(value * value for value in deltas))
        if max_delta > self.max_target_step_rad:
            return None, "target_step", {"max_delta_rad": max_delta, "l2_delta_rad": l2_delta}
        if l2_delta > self.max_target_l2_rad:
            return None, "target_l2", {"max_delta_rad": max_delta, "l2_delta_rad": l2_delta}
        if autonomy_deltas:
            max_excursion = max(abs(value) for value in autonomy_deltas)
            l2_excursion = math.sqrt(sum(value * value for value in autonomy_deltas))
            if max_excursion > self.max_autonomous_joint_excursion_rad:
                return None, "autonomy_excursion", {
                    "max_excursion_rad": max_excursion,
                    "l2_excursion_rad": l2_excursion,
                }
            if l2_excursion > self.max_autonomous_joint_excursion_l2_rad:
                return None, "autonomy_excursion_l2", {
                    "max_excursion_rad": max_excursion,
                    "l2_excursion_rad": l2_excursion,
                }
        return normalized, "", {"max_delta_rad": max_delta, "l2_delta_rad": l2_delta}

    def _reject_target(self, reason, details):
        autonomous_reject = self.execution_state in AUTONOMOUS_STATES
        with self.lock:
            self.active = False
            # A discontinuous solution during autonomous execution must abort
            # and remain latched. During startup or teleoperation, dropping the
            # target and reseeding RelaxedIK is sufficient and keeps teleop usable.
            self.safety_latched = autonomous_reject
            self.prev_t = None
            self.settle_start = None
            self.prev_v_cmd = {j: 0.0 for j in self.joint_names}
        self._send_zero_vel()
        self._publish_current_joint_reset()
        now = time.time()
        if not autonomous_reject:
            # Let RelaxedIK consume its joint reset and the joystick's current
            # Cartesian pose re-anchor before validating another solver output.
            # Without this quiet window, stale solutions trigger an endless
            # reject/reset loop and teleoperation cannot recover.
            self.teleop_resync_until = now + self.teleop_resync_quiet_sec
        event_name = "ik_safety_reject" if autonomous_reject else "ik_target_resync"
        payload = {
            "event": event_name,
            "latched": autonomous_reject,
            "node": rospy.get_name(),
            "stamp": rospy.Time.now().to_sec(),
            "reason": str(reason),
            "execution_state": self.execution_state,
        }
        payload.update(details)
        encoded = json.dumps(payload, sort_keys=True)
        self.safety_status_pub.publish(String(data=encoded))
        if autonomous_reject:
            rospy.logerr_throttle(
                max(0.1, self.safety_event_cooldown_sec),
                "[joint_velocity_controller] rejected unsafe IK target: %s",
                encoded,
            )
        else:
            rospy.logwarn_throttle(
                max(0.1, self.safety_event_cooldown_sec),
                "[joint_velocity_controller] dropped IK target and resynchronized: %s",
                encoded,
            )
        if now - self.last_safety_event_time >= self.safety_event_cooldown_sec:
            self.study_event_pub.publish(String(data=encoded))
            self.last_safety_event_time = now

    def _target_cb(self, msg: JointState):
        """New target: reset PD memory so derivative starts at 0 (no kick)."""
        if self.paused:
            return
        if self.startup_resets_remaining > 0 or time.time() < self.startup_accept_after:
            return
        if time.time() < self.teleop_resync_until:
            return
        if self.safety_latched:
            self._send_zero_vel()
            return
        name_map = _name_map(msg)
        proposed = {}
        if name_map:
            missing = [j for j in self.joint_names if j not in name_map]
            if missing:
                self._reject_target("missing_joints", {"missing_joints": missing})
                return
            proposed = {j: float(name_map[j]) for j in self.joint_names}
        else:
            if not msg.position or len(msg.position) < len(self.joint_names):
                self._reject_target("insufficient_positions", {})
                return
            proposed = {
                joint: float(value)
                for joint, value in zip(
                    self.joint_names, msg.position[:len(self.joint_names)]
                )
            }
        q_now = self.limb.joint_angles()
        safe_target, reason, details = self._validate_target(proposed, q_now)
        if safe_target is None:
            self._reject_target(reason, details)
            return
        with self.lock:
            self.target.update(safe_target)

            # Reset PD state w.r.t current q so initial derivative = 0
            for j in self.joint_names:
                self.prev_err[j] = self.target[j] - q_now[j]
            self.prev_t = time.time()
            self.settle_start = None
            self.active = True

    def _pause_cb(self, msg: Bool):
        self.paused = bool(msg.data)
        if self.paused:
            with self.lock:
                self.active = False
                self.prev_t = None
                self.settle_start = None
            self._send_zero_vel()

    def _loop(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            if self.paused:
                self._send_zero_vel()
                rate.sleep()
                continue
            if not self.active:
                # Keep streaming zeros to be safe
                self._send_zero_vel()
                rate.sleep()
                continue

            now = time.time()
            q = self.limb.joint_angles()  # dict {joint: pos}

            # Compute errors
            err = {}
            max_abs_err = 0.0
            for j in self.joint_names:
                e = self.target[j] - q[j]
                err[j] = e
                ae = abs(e)
                if ae > max_abs_err:
                    max_abs_err = ae

            # Check convergence: within pos_tol on all joints for settle_time
            if max_abs_err <= self.pos_tol:
                if self.settle_start is None:
                    self.settle_start = now
                if (now - self.settle_start) >= self.settle_time:
                    self._send_zero_vel()
                    self.active = False
                    rate.sleep()
                    continue
            else:
                self.settle_start = None

            # PD step
            if self.prev_t is None:
                dt = self.dt_nom
            else:
                dt = max(1e-3, now - self.prev_t)

            v_cmd = {}
            for j in self.joint_names:
                de = (err[j] - self.prev_err[j]) / dt
                v = self.kp * err[j] + self.kd * de
                if v > self.max_abs_vel:
                    v = self.max_abs_vel
                elif v < -self.max_abs_vel:
                    v = -self.max_abs_vel
                max_dv = self.max_accel_rad_s2 * dt
                v = max(
                    self.prev_v_cmd[j] - max_dv,
                    min(self.prev_v_cmd[j] + max_dv, v),
                )
                v_cmd[j] = v
                self.prev_err[j] = err[j]
                self.prev_v_cmd[j] = v

            if self.log_v_cmd:
                rospy.loginfo_throttle(
                    max(0.01, self.log_v_cmd_period_sec),
                    "[joint_velocity_controller] dt=%.4f max_abs_err=%.4f max_abs_vel=%.3f v_cmd=%s",
                    dt,
                    max_abs_err,
                    self.max_abs_vel,
                    v_cmd,
                )

            self.prev_t = now

            if not self.dry_run:
                self.limb.set_joint_velocities(v_cmd)
            else:
                rospy.loginfo_throttle(1.0, "Dry-run velocities: %s", v_cmd)

            rate.sleep()
        self._send_zero_vel()

    def _send_zero_vel(self):
        zeros = {j: 0.0 for j in self.joint_names}
        self.prev_v_cmd = dict(zeros)
        if not self.dry_run:
            self.limb.set_joint_velocities(zeros)

def main():
    rospy.init_node("sawyer_pd_vel_single_target")
    JointVelController()
    rospy.spin()

if __name__ == "__main__":
    main()
