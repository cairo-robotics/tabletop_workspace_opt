#!/usr/bin/env python3
"""Inject isolated candidate/joystick topics and collect learned-Q shadow diagnostics."""

import argparse
import json
import math
import os

import rospy
from intera_core_msgs.msg import EndpointState
from sensor_msgs.msg import Joy
from std_msgs.msg import Int32MultiArray, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default=os.path.join(root, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--messages", type=int, default=12)
    parser.add_argument("--output", default=os.path.join(
        root, "results", "learned_q", "ros_shadow_smoke_v1", "probe_summary.json"))
    args = parser.parse_args(rospy.myargv()[1:])
    with open(args.layout, encoding="utf-8") as handle:
        layout = json.load(handle)
    ids = [int(value) for value in layout["candidate_ids"]]
    positions = layout["optimized_positions"]

    rospy.init_node("learned_q_shadow_probe", anonymous=True)
    candidate_pub = rospy.Publisher("/shadow_test/candidates", Detection2DArray, queue_size=1, latch=True)
    allowed_pub = rospy.Publisher("/shadow_test/allowed_ids", Int32MultiArray, queue_size=1, latch=True)
    joy_pub = rospy.Publisher("/shadow_test/joy", Joy, queue_size=5)
    phase_pub = rospy.Publisher("/shadow_test/phase", String, queue_size=1, latch=True)
    latest_ee = [None]
    predictions = []
    rospy.Subscriber("/robot/limb/right/endpoint_state", EndpointState,
                     lambda msg: latest_ee.__setitem__(0, msg.pose.position), queue_size=1)
    rospy.Subscriber("/shadow_test/pomdp/prediction", String,
                     lambda msg: predictions.append(json.loads(msg.data)), queue_size=50)
    rospy.sleep(1.0)

    detections = Detection2DArray()
    detections.header.stamp = rospy.Time.now()
    for candidate_id in ids:
        xy = positions[str(candidate_id)]["xy"]
        detection = Detection2D()
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.id = candidate_id
        hypothesis.score = 1.0
        hypothesis.pose.pose.position.x = float(xy[0])
        hypothesis.pose.pose.position.y = float(xy[1])
        hypothesis.pose.pose.position.z = -0.04
        hypothesis.pose.pose.orientation.w = 1.0
        detection.results.append(hypothesis)
        detections.detections.append(detection)
    allowed_pub.publish(Int32MultiArray(data=ids))
    candidate_pub.publish(detections)
    phase_pub.publish(String("select_sandwich_item"))

    rate = rospy.Rate(10)
    while not rospy.is_shutdown() and len(predictions) < args.messages:
        if latest_ee[0] is not None:
            goal = positions[str(ids[0])]["xy"]
            dx = float(goal[0]) - float(latest_ee[0].x)
            dy = float(goal[1]) - float(latest_ee[0].y)
            norm = max(math.hypot(dx, dy), 1e-9)
            joy = Joy()
            joy.header.stamp = rospy.Time.now()
            joy.axes = [dy / norm, dx / norm]
            joy_pub.publish(joy)
        rate.sleep()
    selected = predictions[-args.messages:]
    backends = [row.get("qmdp_assistance", {}).get("backend", {}) for row in selected]
    report = {
        "messages": len(selected),
        "learned_comparisons": sum("learned_action_xyz" in row for row in backends),
        "fallbacks": sum(bool(row.get("fallback_reason")) for row in backends),
        "fallback_reasons": sorted(set(row.get("fallback_reason") for row in backends if row.get("fallback_reason"))),
        "executed_backends": sorted(set(row.get("executed_backend") for row in backends)),
        "angles_deg": [row["learned_vs_analytical_angle_deg"] for row in backends
                       if "learned_vs_analytical_angle_deg" in row],
        "inference_latency_ms": [row["learned_q"]["inference"]["inference_latency_ms"]
                                 for row in backends if "learned_q" in row],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
