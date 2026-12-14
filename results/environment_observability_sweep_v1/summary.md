# Environment observability sweep v1

## Hypothesis

If environment geometry is a general shared-autonomy design primitive, then a
purely geometric target-separation measure should predict when structurally
different intent decoders become correctly confident.

## Method

- 100 uniformly sampled layouts satisfying object-footprint, tabletop,
  plate-clearance, and center-reach-bound constraints.
- The recorded naive two-row layout and the current optimized layout were added
  as named reference conditions, for 102 layouts total.
- Seven targets and 100 matched medium-noise early-motion traces per target.
- Two held-out intent decoders:
  - a memoryless nearest-direction decoder;
  - a temporally filtered Bayesian decoder.
- Geometry metrics were computed before decoder evaluation and were not fitted
  to decoder outcomes.

This sweep evaluates intent decoding only; it is not a MuJoCo grasp-success
study. The 100 sampled layouts are geometrically feasible and center-reach
bounded but have not each undergone the full IK/grasp validation pipeline.

## Result

![Observability transfer](observability_transfer.png)

Across the 100 random layouts, mean target minimum start-angle separation was
strongly associated with earlier correct confidence:

| Held-out decoder | Spearman correlation | 95% layout-bootstrap CI |
|---|---:|---:|
| Memoryless nearest direction | -0.83 | [-0.89, -0.74] |
| Bayesian temporal filter | -0.89 | [-0.93, -0.82] |

The reference layouts moved in the predicted direction:

| Quantity | Naive layout | Optimized layout |
|---|---:|---:|
| Mean target minimum start-angle separation | 5.73 deg | 14.51 deg |
| Minimum pairwise start angle | 2.43 deg | 11.73 deg |
| Memoryless early-horizon top-intent accuracy | 57.86% | 79.57% |
| Bayesian early-horizon top-intent accuracy | 60.29% | 78.43% |
| Memoryless first-correct-confident step (capped) | 16.60 | 15.84 |
| Bayesian first-correct-confident step (capped) | 12.77 | 9.31 |

## Quick conclusion

The pilot supports the proposed mechanism: an algorithm-independent property of
the environment--early target-direction separation--predicts intent-inference
speed for both a memoryless decoder and a Bayesian temporal decoder. This is
evidence for environment-level intent observability, not yet evidence of task
success across arbitrary shared-autonomy controllers.

## Follow-up status

- Layout-bootstrap intervals are now reported above.
- A VLM/MuJoCo nearest-direction pilot and a headless Bayesian/POMDP
  cross-optimization transfer matrix have been completed.
- Full IK/grasp validation of a stratified random-layout subset, target-count
  generalization, and start-pose generalization remain future work.
