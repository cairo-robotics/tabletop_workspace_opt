# Sawyer workspace study snapshot

This branch contains the ROS study pipeline, simulation and analysis scripts, layout banks and scores, and selected model checkpoints.

## Restore on another computer

Clone the branch into the source directory of a ROS Noetic catkin workspace. Use the system Python for ROS nodes. Install ROS dependencies with rosdep and the Python dependencies from the repository requirements files for the workloads you intend to run.

```bash
cd ~/catkin_ws/src
git clone --branch backup/sawyer-workspace-study-2026-12-14 https://github.com/cairo-robotics/tabletop_workspace_opt.git
cd ~/catkin_ws
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src -r -y
catkin_make
source devel/setup.bash
```

The lab workspace contains these separate repositories. These revisions identify their local HEADs.

| Repository | Revision |
|---|---|
| RethinkRobotics/intera_common | a298fec02b8300e23841085a73c2039261c3d43c |
| RethinkRobotics/intera_sdk | 6614dec1c5c2e7a74db1af6d01811d1332801785 |
| RethinkRobotics/sawyer_robot | d1ef3d0ca83d0a943839783efd9b162e6930f2b7 |
| gyanigk/relaxed_ik_ros1 | 4daf09c19b26c3251732ac7aa7e474b5e26cf58c |
| IntelRealSense/realsense-ros | 2e1ecd5088072e3236aca52fa12e3b593c0a2359 |
| ros-perception/vision_msgs | 0c916da414830456bd7d011af08ba150d1dc5627 |
| yi-shiuan-tung/mujoco_sawyer_ros | 49f86d1106811cd9205551918565948144602d55 |

The lab copies of intera_sdk, relaxed_ik_ros1, realsense-ros and mujoco_sawyer_ros have local changes. Restore any lab-required patches, camera calibration, controller settings and external model assets separately. Configure ROS networking for the local Sawyer before hardware use.

## Offline checks

```bash
roslaunch tabletop_workspace_opt breakfast_real_supplemental_smoke.launch controller:=map pick_and_place:=true --dump-params
roslaunch tabletop_workspace_opt breakfast_real_supplemental_smoke.launch controller:=qmdp pick_and_place:=true enable_assistance:=true --dump-params
```

The current QMDP teleoperation path expects an assist-active publisher. Verify that signal and confirm action injection before collecting QMDP assistance data. Pick-and-place also requires calibration and a local hardware smoke test.

The early-prefix analyzer is `scripts/analyze_real_breakfast_early_prefix.py`. It requires the matching bag, trial JSONL and probability JSONL. Keep those inputs in the approved study storage. The descriptive report is in `results/real_breakfast_early_prefix/FORMATIVE_PILOT_SUMMARY.md`.
