# Task-conditioned geometry descriptor experiment

## What is new relative to the previous layout optimizer?

Our previous work could optimize a workspace for one specified intent observer, but it could not determine whether the resulting geometry contained reusable intent information or merely overfit that observer. We can now quantify task-conditioned trajectory distinguishability independently of decoder outcomes and test whether it predicts performance across held-out layouts, start states, shared-autonomy mechanisms, and manipulation tasks.

## Hypothesis

A useful environment-level descriptor should predict downstream intent inference without using decoder predictions or episode outcomes in its definition. A task-conditioned descriptor should be especially useful for early inference time because it accounts for how candidate goals induce different control signals along task trajectories, rather than measuring only angular separation at one start state.

## Descriptors

- `J_obs`: mean nearest-goal angular separation over the evaluated start states. It is static and direction based.
- `J_task`: lower-tail (20% CVaR) separation between goal-conditioned ideal control signals integrated over an early trajectory prefix. It is evaluated over task phases and start states but does not use decoder outputs, confidence, success, or completion time.
- `J_sep`: the original observer-aware trajectory-slack objective based on the Boltzmann/Gaussian observation formulation.

## Step-by-step experiment

1. Constructed 100 physically constrained breakfast layouts using the six existing cereal/milk objects and fixed side-grasp approach geometry.
2. Defined two three-way intent decisions: select an ingredient, then select a milk carton.
3. Evaluated the ingredient phase from five deterministic start offsets around the nominal pose.
4. Evaluated the milk phase from start states conditioned on each possible preceding ingredient, again with five offsets.
5. Computed all three descriptors without running an intent decoder.
6. Ran matched stochastic virtual-user episodes under Boltzmann/MAP and POMDP/QMDP. Each layout used 180 episodes per mechanism; target, start-index, repetition, and noise seeds were matched across layouts. The full batch contains 36,360 episodes including the practical arc baseline.
7. Measured commit accuracy, failure-capped first-correct-confidence time (FCC), and wrong-confident fraction.
8. Computed Spearman correlations across the 100 random layouts and layout-level bootstrap 95% confidence intervals (5,000 resamples).

## Primary result

| Descriptor | MAP accuracy | MAP FCC | QMDP accuracy | QMDP FCC |
|---|---:|---:|---:|---:|
| `J_obs` | .682 [.532, .795] | -.735 [-.831, -.606] | .750 [.625, .841] | -.782 [-.855, -.679] |
| `J_task` | **.788 [.690, .858]** | **-.891 [-.932, -.821]** | **.804 [.713, .871]** | **-.896 [-.935, -.830]** |
| `J_sep` | .657 [.512, .770] | -.617 [-.734, -.471] | .598 [.441, .724] | -.592 [-.722, -.433] |

Values are Spearman rho with layout-bootstrap 95% confidence intervals. A positive accuracy correlation and a negative FCC correlation are favorable.

`J_task` improves the performance-aligned FCC correlation over `J_obs` by .155 for MAP (95% CI [.064, .262]) and .114 for QMDP ([.030, .211]). Its accuracy advantage over `J_obs` is positive but not conclusive for MAP (.106, CI [-.002, .218]) or QMDP (.054, CI [-.055, .164]). Relative to `J_sep`, `J_task` has a positive correlation advantage for all four primary breakfast conditions.

This is consistent with the intended role of `J_task`: it is most clearly better at predicting *when* usable intent evidence appears along task execution. It should not be claimed to dominate every descriptor for every failure mode; `J_obs` predicts wrong-confident fraction more strongly in this task.

## Selection-level interpretation

The ten layouts with the highest `J_task` have mean MAP accuracy 97.7% and FCC 1.02 s, and mean QMDP accuracy 96.9% and FCC 1.08 s. Across all random layouts, the corresponding medians are 91.7% and 3.18 s for MAP, and 89.4% and 3.74 s for QMDP.

The practical arc baseline is an important counterexample: it lies at the 74th percentile of `J_task` but only the 12th percentile for MAP accuracy and fifth percentile for QMDP accuracy. Therefore, `J_task` is a strong population-level predictor but not a sufficient guarantee for every individual layout. This baseline should be shown rather than hidden, and the paper should state that controller-specific refinement remains useful after environment-level screening.

## Cross-task interpretation

On the sandwich task, `J_task` is strongest for MAP and QMDP FCC, while `J_obs` remains stronger for commit accuracy. On the breakfast task, `J_task` is strongest for both accuracy and FCC under both mechanisms. The defensible conclusion is therefore not that one descriptor universally replaces all others. Rather, task-conditioned trajectory separation provides information beyond static start-angle separation and transfers particularly consistently to early inference efficiency across two tasks and two assistance mechanisms.

The breakfast experiment currently evaluates MAP and QMDP, not a separately retrained breakfast GRU. The existing frozen-GRU result remains a sandwich-task held-out-decoder test. A breakfast learned-decoder experiment would be required before claiming simultaneous cross-task and cross-decoder transfer.

## Files

- `../breakfast_descriptor_transfer_v1/layout_results.csv`: per-layout descriptors and outcomes.
- `breakfast_correlations_bootstrap.csv`: breakfast correlations and bootstrap intervals.
- `breakfast_descriptor_correlation_differences.csv`: paired bootstrap contrasts between descriptor correlations.
- `breakfast_baseline_percentiles.csv`: practical baseline position in the random-layout distribution.
- `cross_task_primary_correlations.csv`: raw sandwich/breakfast primary correlations.
- `cross_task_descriptor_heatmap_aligned.png`: paper-ready performance-aligned summary (FCC signs are reversed only for visualization).
- `breakfast_descriptor_scatter.png`: scatter diagnostics.

