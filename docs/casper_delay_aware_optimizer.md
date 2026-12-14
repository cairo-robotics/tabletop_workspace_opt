# CASPER Delay-Aware Layout Optimization

## Implemented instrumentation

`casper_lite_online_node.py` now records one timing trace for every completed
request. The trace separates:

- deferred trigger wait;
- worker queue wait;
- visual-prompt rendering;
- prompt construction;
- VLM backend wall time;
- decision post-processing;
- decision-to-publish time;
- observation-to-decision and end-to-end latency;
- end-effector pose drift while inference is running.

Predictions rejected because the candidate set, task generation, observation
age, or robot pose changed are retained as `prediction_dropped` records. User
accept/reject events are retained as `confirmation_event` records and linked to
the latest confident prediction.

## Delay-aware replay

Replay a physical run with its measured latency:

```bash
python3 scripts/evaluate_casper_delay_replay.py \
  --prediction-jsonl logs/casper_online_predictions_RUN.jsonl \
  --trial-jsonl logs/user_study_trials_RUN.jsonl \
  --latency-mode recorded \
  --required-consecutive 1 \
  --output-json results/casper_delay_replay_RUN.json \
  --trial-output results/casper_delay_replay_RUN.csv
```

Counterfactual replay with a 1.0 second VLM:

```bash
python3 scripts/evaluate_casper_delay_replay.py \
  --prediction-jsonl logs/casper_online_predictions_RUN.jsonl \
  --trial-jsonl logs/user_study_trials_RUN.jsonl \
  --latency-mode fixed \
  --fixed-latency-sec 1.0 \
  --output-json results/casper_delay_fixed_1s_RUN.json \
  --trial-output results/casper_delay_fixed_1s_RUN.csv
```

Monte Carlo replay using the empirical latency distribution from several runs:

```bash
python3 scripts/evaluate_casper_delay_replay.py \
  --prediction-jsonl 'logs/casper_online_predictions_EVAL*.jsonl' \
  --trial-jsonl 'logs/user_study_trials_EVAL*.jsonl' \
  --latency-mode bootstrap \
  --latency-source-jsonl 'logs/casper_online_predictions_TRAIN*.jsonl' \
  --rollouts 500 \
  --max-observation-age-sec 6.0 \
  --output-json results/casper_delay_bootstrap.json \
  --trial-output results/casper_delay_bootstrap_trials.csv
```

Primary replay metrics are final intent match, false-confident prediction rate,
intent switches per trial, first correct confident time, first correct commit
time, late responses, stale responses, and observation age.

## CASPER-specific optimizer plan

### Geometry feature extraction

The lightweight extractor evaluates a layout without calling the VLM or
running an optimizer:

```bash
python3 scripts/extract_casper_layout_features.py \
  --layout-json results/casper_layout_calibration/LAYOUT_layout.json \
  --output-json results/casper_layout_calibration/LAYOUT_features.json \
  --per-goal-csv results/casper_layout_calibration/LAYOUT_features.csv
```

It accepts archived physical layouts with an `objects` list and optimizer
artifacts with `initial_positions` or `optimized_positions`. The output keeps
raw, interpretable features rather than applying uncalibrated objective
weights:

- nominal and robust start-region angular separation;
- nominal, early-path, and robust corridor clearance;
- distractor crossings and crossing probability over the plate region;
- target travel distance and pairwise object surface clearance;
- bread-top/bread-bottom angular and surface separation;
- candidate and prompt image counts for later latency calibration.

Use `--start-x` and `--start-y` to override a layout's `plate_xy`. The physical
layout archives should retain the measured plate center because plate movement
changes the approach geometry.

Generate a cheap baseline-seeded geometry pilot without VLM calls or global
optimization:

```bash
python3 scripts/generate_casper_pilot_layout.py \
  --input-layout results/casper_layout_calibration/unoptimized_RUN_layout.json \
  --samples 5000 \
  --seed 6102 \
  --output-layout results/casper_layout_pilot/layout_seed6102_from_baseline.json \
  --output-image results/casper_layout_pilot/layout_seed6102_from_baseline.png
```

This pilot generator locally mutates the measured unoptimized layout without
imposing a fan, circle, row, or other topology. Each object remains within a
configured displacement of its baseline position. Candidates are ranked
lexicographically. Its uncalibrated early-evidence surrogate now ranks the
worst and mean target risk before full-path geometry. Risk combines robust
short-trajectory direction SNR, target-versus-distractor progress advantage,
and the trajectory length required for reliable direction evidence. Crossings,
corridor clearance, bread-pair separation, and travel distance remain physical
constraints and tie-breakers. It is a calibration-layout generator, not a
substitute for the learned CASPER surrogate or the final optimizer.

### 1. Freeze the comparison protocols

Keep the accepted POMDP layout and optimizer configuration unchanged. CASPER
gets a separate layout objective and separate output directory. Use the same
task sequence, physical object sizes, plate start region, workspace bounds, and
paired trial protocol for both methods.

### 2. Build a CASPER calibration dataset

Collect a small but deliberately diverse set of layouts, not only the current
baseline and best layout. Include layouts with corridor crossings, clustered
objects, large angular separation, and visually similar neighbors. For every
layout run the same target order and retain all prediction, dropped-prediction,
confirmation, and trial logs.

Generate six physically feasible calibration layouts from a measured baseline:

```bash
python3 scripts/generate_casper_calibration_layouts.py \
  --input-layout results/casper_layout_calibration/unoptimized_RUN_layout.json \
  --count 6 \
  --candidate-pool 2500 \
  --primary-target-id 30 \
  --density-radius-m 0.18 \
  --seed 6201 \
  --output-dir results/casper_layout_calibration/design_6201
```

The generator uses diversity selection, not optimization. Test every selected
layout with the same target order; do not report these layouts as optimized.
Its default bounds match the manual labeler's bird's-eye table ROI, so complete
object masks remain projectable during manual segmentation. In addition to
aggregate geometry, selection explicitly spans the first-stage target's local
neighbor count, nearest surface clearance, robust angle, direction/progress
evidence, corridor-crossing probability, nearest-target probability, and
required observation displacement. `manifest.json` reports the selected range
relative to the feasible candidate pool for every design feature.

When unconstrained diversity selection produces plate-centric fan/ring layouts,
generate practical structured calibration conditions instead:

```bash
python3 scripts/generate_casper_structured_calibration_layouts.py \
  --input-layout results/casper_layout_calibration/unoptimized_20261006_151221_layout.json \
  --primary-target-id 30 \
  --density-radius-m 0.18 \
  --output-dir results/casper_layout_calibration/structured_6301
```

This design uses rows, staggered grids, columns, and depth bands. Some conditions
share the same geometry but change object assignment, allowing semantic/bread
ambiguity to be separated from geometric ambiguity. These remain calibration
conditions rather than optimized layouts.

### 3. Extract layout-to-observation features

For each target and likely approach trajectory compute:

- angular separation from each distractor at the plate start region;
- target/distractor path-corridor crossings and minimum corridor clearance;
- target distance and excess travel distance;
- object and mask separation in the pseudo-semantic map;
- expected candidate count and prompt size;
- visual similarity group penalties, especially top/bottom bread;
- robustness under plate-start and object-placement perturbations.

The v2 extractor also models the evidence actually available at the early VLM
trigger instead of assuming that the full target path has already been seen:

- short-trajectory direction signal-to-noise ratio;
- semantic-map trajectory displacement in pixels;
- required displacement for a configurable directional confidence level;
- target distance rank and nearest-distractor margin at the observed endpoint;
- target-rank changes and travel accumulated while the VLM response is delayed;
- the probability that these properties remain valid across the plate region.

These early-evidence features must be calibrated against physical VLM logs
before they receive optimizer weights. In particular, optimizing endpoint rank
alone can force an artificial equal-radius ring, while optimizing angle alone
can ignore the VLM's nearest-object bias.

Join target-level v2 features to physical replay outcomes with:

```bash
python3 scripts/build_casper_surrogate_dataset.py \
  --run results/casper_layout_calibration/LAYOUT_A_features.json \
        results/casper_layout_calibration/LAYOUT_A_trials.csv \
  --run results/casper_layout_calibration/LAYOUT_B_features.json \
        results/casper_layout_calibration/LAYOUT_B_trials.csv \
  --output-csv results/casper_layout_calibration/surrogate_dataset.csv \
  --metadata-output results/casper_layout_calibration/surrogate_dataset.json
```

Do not fit a statistical surrogate until the dataset contains enough
independent layouts. Repeated targets within one layout are correlated samples,
so train/validation splits must be grouped by layout rather than by trial.

### 4. Fit a lightweight CASPER surrogate

Do not call the paid VLM in every inner-loop optimizer evaluation. Fit and
calibrate a small probabilistic surrogate from the physical CASPER logs. It
should estimate, per observation, the probability of correct confidence,
wrong confidence, no decision, and target switching from the layout features.
Bootstrap latency from measured logs, conditioned on model, prompt mode,
candidate count, and image count when enough data are available.

### 5. Evaluate layouts in a delayed closed loop

Sample plate starts, object placement error, joystick approach variation, VLM
outcome, and VLM latency. Apply each predicted intent only when its delayed
response becomes available. Reject stale responses with the same policy used by
the online node.

Use a risk-aware minimization objective such as:

```text
J = w1 * CVaR90(time_to_first_correct_confident)
  + w2 * mean(time_to_correct_commit)
  + w3 * false_confident_rate
  + w4 * intent_switches_per_trial
  + w5 * late_or_stale_response_rate
  + w6 * travel_distance
  + physical_constraint_penalties
```

False-confident predictions should have the largest penalty. Travel distance is
a secondary term so the optimizer cannot obtain easy recognition merely by
placing every object at an impractical distance.

### 6. Search, then validate with the real VLM

Use the existing constrained continuous layout search with multiple independent
seeds. Rank candidates with the surrogate, retain a diverse top-K set, and run
the real VLM only on those finalists. Reject an optimizer result unless it
improves both mean performance and worst-case/CVaR performance over the
baseline under placement perturbations.

### 7. Physical paired experiment

Compare baseline versus CASPER-optimized layout with counterbalanced order.
Report the five primary metrics separately for pick and place:

1. final intent accuracy;
2. false-confident prediction rate;
3. intent switches per trial;
4. time to first correct confident prediction;
5. task completion time.

Also report observation-to-decision latency and stale/drop rate as system
metrics. They explain performance but are not substitutes for task metrics.

## Immediate next experiment

Run one complete baseline and one complete candidate-layout session with the
new logger, using the same model and prompt configuration. Before starting a
full optimizer search, inspect whether backend time, rendering time, queue wait,
or observation staleness dominates. Then use recorded replay to estimate how
much improvement is possible from layout alone versus a faster local/backend
model.
