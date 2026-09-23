# POMDP/QMDP checkpoint (2026-09-23)

This checkpoint freezes the analytic POMDP/QMDP baseline used for the
workspace-layout experiments.

## Controller

- Intent belief: maximum-entropy observation likelihood with Bayesian updates.
- Goal value: analytic goal-conditioned Dijkstra cost-to-go.
- Assistance: one-step QMDP action minimizing belief-weighted expected cost.
- Safety/interaction gating: assistance requires fresh joystick input and is
  disabled after the user commits to a target.

The current Q value is model-based and is not learned. A learned
goal-conditioned Q function is future work and should be compared against this
checkpoint without changing the layout protocol.

## Layout candidate

The selected candidate is `results/pomdp_layout_search/layout_seed_37.json`.
It was selected from five trajectory-margin optimization seeds and then
evaluated with the closed-loop POMDP layout evaluator.

Independent confirmation used seed 2026 and 50 rollouts per goal (350 trials
per layout):

| Metric | Initial | Optimized |
| --- | ---: | ---: |
| Composite loss | 24.3171 | 8.9322 |
| Mean first correct confident prediction | 10.2503 s | 5.4371 s |
| Worst-goal P90 first correct prediction | 22.3000 s | 8.6200 s |
| Mean false-confident rate | 0.0545 | 0.0000 |
| Mean intent switches | 1.2029 | 0.6229 |
| Mean non-target crossings | 0.5714 | 0.0000 |
| Final intent match | 1.0000 | 1.0000 |
| Reach rate | 1.0000 | 1.0000 |

These are simulation results and do not replace paired physical-robot trials.

## Main launch

```bash
roslaunch tabletop_workspace_opt user_study.launch \
  frontend_stack:=sandwich \
  launch_pomdp_online:=true \
  intent_score_model:=pomdp \
  enable_pomdp_assist_velocity:=true
```
