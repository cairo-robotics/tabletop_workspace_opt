# Robust POMDP Layout Optimization

The frozen nominal baseline is:

```text
config/layout_archive/sandwich_layout_seed2041_nominal.json
```

The robust optimizer keeps the original fast global search, then reranks the
nominal and geometry-slack top candidates under common sampled placement errors.
The reranking objective combines nominal fitness, lower-tail CVaR, and a chance
constraint on geometric and physical validity.

## Search

Run from the package root:

```bash
python3 scripts/optimize_sandwich_layout.py \
  --initial-layout-json config/layout_archive/sandwich_layout_seed2041_nominal.json \
  --initial-layout-key optimized_positions \
  --objective direction_separability \
  --samples 20000 \
  --seed 3101 \
  --start-x 0.51 --start-y -0.33 \
  --start-region-radius-m 0.075 --start-region-samples 16 \
  --plate-x 0.51 --plate-y -0.33 \
  --plate-radius-m 0.075 --plate-clearance-m 0.02 \
  --uniform-object-radius-m 0.03 \
  --max-pick-distance-m 0.50 \
  --min-start-angle-deg 9.0 \
  --min-corridor-clearance-m 0.04 \
  --angular-separation-penalty-weight 20000 \
  --corridor-clearance-penalty-weight 20000 \
  --robust-placement-samples 96 \
  --robust-placement-sigma-m 0.010 \
  --robust-placement-max-m 0.025 \
  --robust-rerank-top-k 200 \
  --robust-cvar-alpha 0.20 \
  --robust-cvar-weight 0.80 \
  --robust-required-valid-rate 0.80 \
  --output-json results/pomdp_layout_robust/layout_seed3101.json \
  --output-png results/pomdp_layout_robust/layout_seed3101.png
```

Because `--local-search` is absent, the archived layout is only a frozen
comparison candidate. Random layouts are sampled globally rather than around
seed2041.

## Closed-loop stress test

```bash
python3 scripts/evaluate_pomdp_layout.py \
  --layout-json results/pomdp_layout_robust/layout_seed3101.json \
  --layout-key optimized_positions \
  --start-x 0.51 --start-y -0.33 \
  --start-region-radius-m 0.075 \
  --uniform-object-radius-m 0.03 \
  --rollouts 200 \
  --layout-position-sigma-m 0.010 \
  --layout-position-max-m 0.025 \
  --user-input-pause-probability 0.20 \
  --output-json results/pomdp_layout_robust/eval_seed3101.json \
  --output-csv results/pomdp_layout_robust/eval_seed3101.csv \
  --output-png results/pomdp_layout_robust/eval_seed3101.png
```

Use the same evaluator arguments for seed2041. Compare composite loss,
worst-goal p90 first-correct time, false-confident rate, switches, crossings,
path excess, reach rate, and final-match rate. Do not promote a robust layout
based only on its optimizer fitness.

## Next-generation search

This mode requires 14 cm minimum center spacing for 3 cm-radius pieces, rewards
additional angular/corridor/separation margin after constraints are satisfied,
and performs final closed-loop POMDP reranking:

```bash
python3 scripts/optimize_sandwich_layout.py \
  --initial-layout-json config/layout_archive/sandwich_layout_seed2041_nominal.json \
  --initial-layout-key optimized_positions \
  --objective direction_separability \
  --samples 20000 --seed 5201 \
  --margin-refinement-samples 10000 \
  --margin-refinement-elites 30 \
  --margin-refinement-sigma-m 0.02 \
  --start-x 0.51 --start-y -0.33 \
  --start-region-radius-m 0.075 --start-region-samples 16 \
  --plate-x 0.51 --plate-y -0.33 \
  --plate-radius-m 0.075 --plate-clearance-m 0.02 \
  --uniform-object-radius-m 0.03 \
  --clearance-m 0.08 \
  --nominal-surface-clearance-m 0.10 \
  --max-pick-distance-m 0.50 \
  --min-start-angle-deg 9.0 \
  --min-corridor-clearance-m 0.04 \
  --angle-margin-reward-weight 500 \
  --corridor-margin-reward-weight 500 \
  --separation-margin-reward-weight 500 \
  --robust-placement-samples 96 \
  --robust-placement-sigma-m 0.010 \
  --robust-placement-max-m 0.025 \
  --robust-rerank-top-k 200 \
  --robust-cvar-alpha 0.20 \
  --robust-cvar-weight 0.80 \
  --robust-required-valid-rate 0.80 \
  --closed-loop-rerank-top-k 12 \
  --closed-loop-rollouts-per-goal 4 \
  --closed-loop-seed 9101 \
  --output-json results/pomdp_layout_robust_v2/layout_seed5201.json \
  --output-png results/pomdp_layout_robust_v2/layout_seed5201.png
```

`--clearance-m` is the physical minimum enforced in perturbed scenarios.
`--nominal-surface-clearance-m` is a stricter design constraint for the planned
layout, so the optimizer reserves space for real placement error instead of
placing objects directly on the physical limit.

## Continuous constrained generation (v3)

The v3 generator uses SLSQP to project globally sampled layouts onto the full
set of physical and intent-geometry constraints. This avoids the rejection
sampling slowdown at larger design margins and prevents candidates that only
look good after soft penalties.

The physical thresholds are used during perturbed validation. The stricter
`nominal-*` thresholds reserve error margin in the layout placed on the table:

```bash
python3 scripts/optimize_sandwich_layout.py \
  --initial-layout-json config/layout_archive/sandwich_layout_seed2041_nominal.json \
  --initial-layout-key optimized_positions \
  --objective direction_separability \
  --samples 0 --seed 5307 \
  --continuous-projection-samples 500 \
  --continuous-projection-maxiter 500 \
  --start-x 0.51 --start-y -0.33 \
  --start-region-radius-m 0.075 --start-region-samples 16 \
  --plate-x 0.51 --plate-y -0.33 \
  --plate-radius-m 0.075 --plate-clearance-m 0.02 \
  --uniform-object-radius-m 0.03 \
  --clearance-m 0.08 \
  --nominal-surface-clearance-m 0.105 \
  --nominal-placement-buffer-m 0.012 \
  --max-pick-distance-m 0.50 \
  --min-start-angle-deg 9.0 \
  --nominal-start-angle-deg 10.5 \
  --min-corridor-clearance-m 0.04 \
  --nominal-corridor-clearance-m 0.05 \
  --angle-margin-reward-weight 500 \
  --corridor-margin-reward-weight 500 \
  --separation-margin-reward-weight 500 \
  --robust-placement-samples 70 \
  --robust-placement-sigma-m 0.010 \
  --robust-placement-max-m 0.025 \
  --robust-rerank-top-k 80 \
  --robust-required-valid-rate 0.80 \
  --closed-loop-rerank-top-k 8 \
  --closed-loop-rollouts-per-goal 2 \
  --output-json results/pomdp_layout_robust_v3/layout_seed5307.json \
  --output-png results/pomdp_layout_robust_v3/layout_seed5307.png
```

Do not promote a layout to a physical experiment unless its minimum per-goal
robust valid rate meets the requested threshold and the closed-loop reach and
final-match rates remain 1.0 under the fixed comparison seed.

### Robust metrics and selection

Robust evaluation reports independent failure sources:

- `robust_physical_valid_rate`: all layout-level collision, boundary, plate,
  and reach constraints remain valid.
- `robust_physical_component_valid_rates`: separate separation, boundary,
  robot-exclusion, plate-exclusion, and reach rates used to diagnose the
  aggregate physical result.
- `robust_min_physical_component_valid_rate`: minimum of those component
  rates. This is used for the reliability gate; the stricter aggregate
  `robust_physical_valid_rate` remains a diagnostic showing how often every
  physical condition held in the same scenario.
- `robust_intent_valid_rate`: minimum per-goal rate for satisfying both angle
  and corridor requirements.
- `robust_per_goal_angle_valid_rate`: per-goal angular validity.
- `robust_per_goal_corridor_valid_rate`: per-goal corridor validity.
- `robust_valid_rate`: compatibility summary equal to the smaller of the
  minimum physical-component rate and intent validity.

Candidate selection is lexicographic rather than controlled by a large scalar
penalty. It first checks whether every physical component and the worst-goal
intent rate meet the requested threshold, then compares the minimum rate,
intent rate, minimum physical-component rate, aggregate physical rate, CVaR,
and finally robust fitness. `robust_penalized_fitness` remains available only
as a diagnostic for older result-processing scripts.

Continuous constrained generation is staged by default. SLSQP first projects
each global seed onto bounds, spacing, plate, and reach constraints. The
physical solution then warm-starts a second projection containing angular and
corridor constraints. Use `--continuous-projection-single-stage` only for an
ablation or solver comparison.

The optimizer rejects under-sampled robust evaluations. The default minimum is
five scenarios per primary goal; use at least ten per goal for reported
experiments (`70` scenarios for all seven sandwich-piece goals).

## Evaluate an existing layout without searching

Use `--evaluate-layout-only` to calibrate the robustness thresholds on an
existing layout. This path does not generate candidates, run SLSQP, refine a
layout, or select an optimized result:

```bash
python3 scripts/optimize_sandwich_layout.py \
  --evaluate-layout-only \
  --initial-layout-json config/layout_archive/sandwich_layout_seed2041_nominal.json \
  --initial-layout-key optimized_positions \
  --objective direction_separability \
  --seed 6401 \
  --start-x 0.51 --start-y -0.33 \
  --start-region-radius-m 0.075 --start-region-samples 16 \
  --plate-x 0.51 --plate-y -0.33 \
  --plate-radius-m 0.075 --plate-clearance-m 0.02 \
  --uniform-object-radius-m 0.03 \
  --clearance-m 0.08 \
  --max-pick-distance-m 0.50 \
  --min-start-angle-deg 9.0 \
  --min-corridor-clearance-m 0.04 \
  --robust-placement-samples 70 \
  --robust-min-samples-per-goal 10 \
  --robust-placement-sigma-m 0.010 \
  --robust-placement-max-m 0.025 \
  --robust-required-valid-rate 0.80 \
  --output-json results/pomdp_layout_evaluation/seed2041.json \
  --output-png results/pomdp_layout_evaluation/seed2041.png
```

Repeat this command with the same `--seed` and evaluation parameters for every
layout being compared. Change only `--initial-layout-json`,
`--initial-layout-key`, and output paths. Add `--evaluate-closed-loop` only
after geometry and robustness calibration; it is intentionally disabled by
default because QMDP rollouts are substantially more expensive.

## Next search target after existing-layout calibration

The calibrated layouts show complementary strengths: seed3103 has perfect
per-goal intent validity but insufficient separation, while seed2041 has useful
spacing but weak boundary/reach robustness and one ambiguous goal. The next
iteration should therefore use seed3103 as the input warm start and preserve
its angular/corridor geometry while repairing physical margins.

The initial target configuration is:

- physical surface clearance: `0.08 m`;
- nominal surface clearance: approximately `0.105 m`;
- physical angle/corridor: `9 deg` and `0.04 m`;
- nominal angle/corridor: `10 deg` and `0.05 m`;
- boundary, plate, and reach reserve: approximately `0.012 m`;
- reliability gate: every physical component and worst-goal intent validity
  must independently reach `0.80`;
- aggregate all-physical validity remains diagnostic rather than a hard gate.

In continuous mode, the input layout is projected as a warm start before global
seeds are evaluated. Margin-refinement mutations are also reprojected, so they
cannot silently destroy spacing, boundary, or reach reserves.

The staged projection first solves physical feasibility and then progressively
tightens angle and corridor constraints over
`--continuous-projection-continuation-steps` stages. A positive
`--max-displacement-m` is also enforced as a hard per-object distance from the
input layout. This preserves the useful seed3103 geometry while making room
between nearby objects instead of allowing the search to replace the whole
arrangement. Continuous-search seeds are sampled inside this same displacement
region, avoiding infeasible global initial guesses when the constraint is on.

The `0.105 m` nominal clearance is deliberate: with independent 1 cm placement
noise, pairwise relative error is larger than 1 cm. The earlier `0.095 m`
nominal clearance left only 1.5 cm above the `0.08 m` physical requirement and
produced a separation validity rate near 0.51.

## Local repair after the VLM workspace study

The standardized VLM study identified `onion` (ID 33) and `bread_top` (ID 35)
as the dominant confusion pair. The old canonical layout had a worst start-ray
angle of only 7.19 degrees. Use constrained local repair instead of a global
layout replacement:

```bash
python3 scripts/optimize_sandwich_layout.py \
  --initial-layout-json results/sandwich_layout_canonical_7cm.json \
  --initial-layout-key optimized_positions \
  --objective trajectory_margin \
  --samples 0 --seed 6231 \
  --continuous-projection-samples 150 \
  --continuous-projection-maxiter 500 \
  --continuous-projection-continuation-steps 5 \
  --proposal-sigma-m 0.04 --max-displacement-m 0.08 \
  --start-x 0.4 --start-y -0.3 --start-jitter-m 0.02 \
  --plate-x 0.4 --plate-y -0.3 \
  --clearance-m 0.03 \
  --min-start-angle-deg 9 --nominal-start-angle-deg 11 \
  --angular-separation-penalty-weight 20000 \
  --output-json results/sandwich_layout_local_angle_repair_seed6231.json \
  --output-png results/sandwich_layout_local_angle_repair_seed6231.png
```

This candidate moves each object by at most 3.98 cm, raises the minimum angle
to 11.0 degrees, and improved paired development-set success from 77.1% to
94.3% for Bayesian SA and from 74.3% to 85.7% for POMDP + learned-Q. These are
tuning results (35 episodes per algorithm), not held-out confirmation.

The optimizer also accepts stricter constraints for empirically observed pairs:

```text
--confusion-pairs 33:35 \
--min-confusion-pair-angle-deg 12 \
--nominal-confusion-pair-angle-deg 14
```

Pair constraints are enforced during continuous projection, nominal feasibility
selection, and robust intent-validity evaluation. They are a constraint, not a
standalone performance proxy: the 14-degree seed6232 smoke test did not remove
all onion-to-bread-top mistakes and is therefore not the promoted candidate.
Use `scripts/compare_optimizer_candidates.py` for paired candidate comparisons,
then confirm the selected layout on unused VLM seeds and random layouts.
