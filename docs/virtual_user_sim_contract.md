# Minimal Virtual-User Shared-Autonomy Contract

This benchmark is the first stage of the VLM virtual-user experiment. It is a
fast 2-D test harness, not a claim that the scripted user models a human.

## Interfaces

```text
virtual_user(state, true_goal, step, disturbances, config) -> joystick velocity
update_belief(state, joystick, goals, belief, config)       -> posterior belief
policy(state, joystick, goals, belief, config)              -> executed velocity
environment(executed velocity)                              -> next state
```

The hidden `true_goal` is available only to the virtual user and evaluator. It
is never passed to Bayesian or POMDP assistance. A future VLM user must replace
only `virtual_user`; MuJoCo must replace only the state transition.

## Paired experiment rule

Every `(layout, true goal, trial)` receives one episode seed. Manual, Bayesian,
and POMDP conditions reuse its angle-noise and lapse schedule. Commands cannot
be numerically identical after policies drive the system to different states;
this is a common-random-numbers comparison of the same exogenous disturbances.

## Current algorithms

- `manual`: executes the scripted joystick directly.
- `bayesian`: updates goal belief from joystick alignment and blends toward the
  maximum-posterior goal with confidence-scaled assistance.
- `pomdp`: uses the same belief and selects a one-step QMDP action minimizing
  expected goal distance plus deviation from the user's command.

The common belief isolates the effect of assistance. Later experiments may add
algorithm-specific observation models, but that should be a named ablation.

## Metrics and logs

`episodes.csv` contains success, completion time, path efficiency, mean control
conflict, wrong confident-commit steps, and final true-goal probability.
`steps.jsonl` records state, user/executed commands, full belief, and commitment
at every step. `summary.json` stores the complete configuration and aggregates.

## Run

```bash
cd /home/gyanig/catkin_ws/src/tabletop_workspace_opt
python3 scripts/virtual_user_sa_benchmark.py --episodes-per-goal 20
python3 -m pytest tests/test_virtual_user_sa_benchmark.py -q
```

Acceptance criteria for this stage are deterministic replay, a noise-free user
that reaches every goal, all three conditions sharing each episode seed, and a
batch run producing inspectable step and episode logs.
