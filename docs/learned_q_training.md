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
  --seed 2026 \
  --output results/learned_q/sawyer_transitions.npz
```

The behavior policy mixes noisy direct-to-goal actions, random actions, and
zero actions. The dataset records state, action, cost, next state, terminal
flag, episode ID, and collection metadata.

## Train

```bash
.venv-mujoco/bin/python scripts/train_goal_conditioned_q.py \
  --input results/learned_q/sawyer_transitions.npz \
  --steps 50000 \
  --batch-size 256 \
  --output results/learned_q/goal_q_model.pt \
  --metrics-output results/learned_q/goal_q_metrics.json
```

The trainer uses cost-minimizing Double-DQN-style fitted Q iteration over a
finite QMDP action set. Train/validation splitting is performed by episode;
each episode receives a newly sampled layout.

## Required validation before ROS deployment

1. Compare learned and analytic Q on held-out layouts using identical starts.
2. Report success, collisions, IK failures, path length, and completion steps.
3. Reject models with worse collision or reach rates than analytic Q.
4. Add a `q_backend:=learned` ROS path with analytic fallback and action limits.
5. Validate in MuJoCo visualization before enabling learned assistance on the
   physical Sawyer.
