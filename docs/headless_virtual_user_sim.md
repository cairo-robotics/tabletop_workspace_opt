# Headless Virtual-User Shared-Autonomy Simulation

This is the batch-search pipeline. It does not use ROS, cameras, AprilTags,
SAM, the dashboard, or a physical robot. Real-world recordings calibrate the
virtual user but are not runtime dependencies.

## Episode

```text
intent joystick -> first X -> automatic pregrasp
                -> pregrasp correction -> second X
                -> automatic grasp -> lift verification
```

The hidden true goal is visible only to the virtual user and evaluator. The
shared-autonomy policy receives the simulated state and joystick command.

The three policies in every paired episode are `manual`, `bayesian`, and
`pomdp`. They share the layout, true goal, trajectory template, random seed,
direction disturbances, and pregrasp error distribution.

## Run

```bash
cd /home/gyanig/catkin_ws/src/tabletop_workspace_opt
python3 scripts/run_headless_sa_experiment.py \
  --layout-json config/headless_sa_layout.example.json \
  --episodes-per-goal 100 \
  --output-dir results/headless_sa/example
```

The default trajectory library is
`results/real_trial_audit/trajectory_library.jsonl`. Only real observations
marked as `teleop` are sampled. Each trajectory is rotated into the current
start-to-goal frame and blended with closed-loop target correction, so it can
be reused under a new layout without blindly replaying world coordinates.

Outputs are:

- `summary.json`: layout, configuration, template count, aggregate metrics;
- `episodes.csv`: paired episode outcomes;
- `steps.jsonl`: phase, state, belief, user command, assisted command, and X
  count at every simulation step.

## Current kinematic grasp model

The fast backend judges grasp success from correct target selection, pregrasp
alignment tolerance, and collision with non-target object footprints. It is a
screening model for layout search, not a physics claim. Layouts selected by
this stage must later be reranked with the MuJoCo backend using contact, object
lift, and grasp retention.
