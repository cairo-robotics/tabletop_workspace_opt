# Learned-Q training

This pipeline learns a goal-conditioned future cost for the existing QMDP
controller. It does not replace intent belief inference. The analytic
Dijkstra QMDP checkpoint remains the deployment baseline until a learned
model passes held-out simulation and physical safety evaluation.

## Environment

The headless Gymnasium environment uses:

- the Sawyer MuJoCo model plus a YAML-generated tabletop scene;
- RelaxedIK Cartesian-to-joint conversion;
- MuJoCo position servos, contacts, and joint limits;
- randomized object layouts and randomized goal selection.

The action is a Cartesian end-effector displacement in metres. Observations
contain end-effector state, Sawyer joint positions, goal-relative geometry,
and padded object-relative geometry. Object names and candidate IDs are not
features.

## Create or edit a scene

Do not edit MuJoCo XML by hand. Copy or edit
`config/scenes/scene_sandwich_training.yaml`; each object only needs a name,
primitive shape, size, XY position, color, and mass. Generate the XML with:

```bash
python3 scripts/generate_mujoco_scene.py \
  --config config/scenes/scene_sandwich_training.yaml
```

The generator writes `src/assets/scene_sandwich_training.xml`, including the
Sawyer model, table, plate, free joints, object geometry, and home keyframe.
Supported primitives are `box`, `cylinder`, `sphere`, and `ellipsoid`.

## Setup

```bash
cd /home/gyanig/catkin_ws/src/tabletop_workspace_opt
python3 -m venv --system-site-packages .venv-mujoco
.venv-mujoco/bin/python -m pip install -r requirements-learned-q.txt
```

The environment expects RelaxedIK at
`/home/gyanig/catkin_ws/src/relaxed_ik_ros1/relaxed_ik_core`. Set
`RELAXED_IK_CORE_PATH` to override that location.

## Smoke test

```bash
.venv-mujoco/bin/python scripts/smoke_test_learned_q_env.py \
  --scene-config config/scenes/scene_sandwich_training.yaml \
  --steps 20 --seed 7 --goal-index 0
```

Success requires valid IK and a reduction in goal distance.

## Collect transitions

Start with a moderate dataset while validating the reward and randomization:

```bash
.venv-mujoco/bin/python scripts/collect_learned_q_transitions.py \
  --scene-config config/scenes/scene_sandwich_training.yaml \
  --transitions 100000 \
  --seed 2027 \
  --teacher-probability 0.60 \
  --obstacle-probability 0.15 \
  --boundary-probability 0.10 \
  --zero-action-probability 0.05 \
  --max-consecutive-unsafe 3 \
  --plate-start-probability 0.50 \
  --home-start-probability 0.20 \
  --object-start-probability 0.20 \
  --random-start-probability 0.10 \
  --output results/learned_q/sandwich_transitions_100k_real_starts.npz
```

The behavior policy selects a persistent mode per episode: noisy
direct-to-goal, obstacle-directed, workspace-boundary, or random exploration.
Zero actions are injected per transition. Episodes are truncated after repeated
unsafe transitions so one failure state cannot dominate the dataset. The
dataset records state, action, cost, next state, terminal flag, episode ID,
policy mode, start profile, and collection metadata. The environment also
labels large single-step joint changes above 0.15 rad as unsafe. Warm-up motion
used to reach plate, object-hover, or random-valid starts is not written to the
training transitions.

The sandwich training scene uses `object_motion: kinematic`. Objects are
randomized at every episode and remain collision-enabled, but they do not gain
free-body velocity during a reach rollout. This is the appropriate model for
learning goal-conditioned reach cost-to-go. Use `object_motion: dynamic` only
for a separate manipulation/contact model after its masses and contacts have
been validated for stable grasp simulation.

## Train

```bash
.venv-mujoco/bin/python scripts/train_goal_conditioned_q.py \
  --input results/learned_q/sandwich_transitions_100k_real_starts.npz \
  --steps 50000 \
  --batch-size 256 \
  --eval-interval 1000 \
  --early-stopping-patience 8 \
  --min-training-steps 5000 \
  --output results/learned_q/sandwich_goal_q_real_starts.pt \
  --metrics-output results/learned_q/sandwich_goal_q_real_starts_metrics.json
```

The trainer uses cost-minimizing Double-DQN-style fitted Q iteration over a
finite QMDP action set. Train/validation splitting is performed by episode;
each episode receives a newly sampled layout. Validation runs periodically,
the lowest-validation-loss checkpoint is retained, and training stops after
the configured number of checks without improvement.

## Closed-loop evaluation

Use paired seeds, layouts, goals, and realistic start profiles for learned and
direct-goal policies:

```bash
.venv-mujoco/bin/python scripts/evaluate_goal_conditioned_q.py \
  --checkpoint results/learned_q/sandwich_goal_q_real_starts.pt \
  --scene-config config/scenes/scene_sandwich_training.yaml \
  --episodes 140 \
  --seed 3031 \
  --output results/learned_q/sandwich_goal_q_real_starts_closed_loop.json
```

The evaluator stops a rollout at the first collision, IK failure, or dangerous
joint motion and reports aggregate, per-goal, and per-start-profile metrics.

## Required validation before ROS deployment

1. Compare learned and analytic Q on held-out layouts using identical starts.
2. Report success, collisions, IK failures, path length, and completion steps.
3. Reject models with worse collision or reach rates than analytic Q.
4. Add a `q_backend:=learned` ROS path with analytic fallback and action limits.
5. Validate in MuJoCo visualization before enabling learned assistance on the
   physical Sawyer.

## Real-robot Q backend

The online POMDP node keeps the MaxEnt belief update unchanged and selects the
assistance action with either the analytical cost-to-go or the learned
goal-conditioned Q function. Learned inference reconstructs the training state
from the Sawyer endpoint state, ordered `right_j0` through `right_j6` joint
positions, and the current candidate registry. Invalid, stale, non-finite, or
out-of-distribution learned inputs fall back to the analytical action.

The MuJoCo table is vertically offset from the physical Sawyer workspace. For
the current sandwich setup, real object labels near `z=-0.04 m` map to simulated
object heights near `z=0.92 m`, so the launch defaults use a `0.96 m` z offset.
For the default planar QMDP action space, goal height is fixed to the training
distribution mean because destination-label z is not part of the XY decision.
The `0.10 m` goal hover is used when 3D learned actions are enabled. Recalibrate
these values if the physical table or label convention changes.

Start with non-actuating shadow comparison:

```bash
roslaunch tabletop_workspace_opt user_study.launch \
  frontend_stack:=sandwich \
  launch_pomdp_online:=true \
  intent_score_model:=pomdp \
  enable_pomdp_assist_velocity:=true \
  pomdp_qmdp_q_backend:=learned \
  pomdp_learned_q_shadow_mode:=true
```

In shadow mode, the analytical action is published while the learned action,
angle difference, state z-score, model latency, and fallback reason are written
to `logs/pomdp_predictions_*.jsonl`. Only after those logs show fresh joint
states, no OOD fallbacks, and reasonable action agreement should learned
assistance be enabled:

```bash
roslaunch tabletop_workspace_opt user_study.launch \
  frontend_stack:=sandwich \
  launch_pomdp_online:=true \
  intent_score_model:=pomdp \
  enable_pomdp_assist_velocity:=true \
  pomdp_qmdp_q_backend:=learned \
  pomdp_learned_q_shadow_mode:=false
```
