# Offline CASPER Layout Optimizer

The default pipeline uses an explainable analytical visual-motion objective.
It does not require recorded predictions, API calls, or surrogate training.
The older learned-surrogate pipeline remains available only for reproducing
earlier experiments. Physical testing is reserved for the baseline and a small
number of final layouts.

## 1. Analytical search (default)

```bash
BASELINE_LAYOUT=$(ls -t results/casper_layout_calibration/unoptimized_*_layout.json | head -n 1)

python3 scripts/optimize_casper_layout_offline.py \
  --objective-mode analytical \
  --input-layout "$BASELINE_LAYOUT" \
  --samples 5000 \
  --seed 8201 \
  --output-layout results/casper_offline/layout_analytical_seed8201.json \
  --shortlist-output results/casper_offline/layout_analytical_seed8201_shortlist.json \
  --output-image results/casper_offline/layout_analytical_seed8201.png \
  --history-output results/casper_offline/layout_analytical_seed8201_history.csv
```

## 2. Legacy surrogate pipeline

The remaining trajectory-library and surrogate sections document the earlier
pipeline. They are not required by the analytical optimizer.

### 2.1 Build the trajectory library

```bash
python3 scripts/build_casper_trajectory_library.py \
  --observation-jsonl 'logs/casper_observations_*.jsonl' \
  --output results/casper_offline/trajectory_library.jsonl \
  --metadata-output results/casper_offline/trajectory_library_metrics.json
```

The builder converts trajectories into goal-relative longitudinal and lateral
coordinates. Logs from older prompt versions are valid here because they only
describe user motion. It rejects histories that start at the target, fail to
make target progress, or have implausible path efficiency; these checks prevent
normalization from amplifying a short post-arrival motion into a large
counterfactual trajectory.

### 2.2 Train the current-prompt outcome surrogate

Pass prediction/trial files from runs that used the same prompt style and
online decision policy. Do not mix ablation prompts into the primary model.

```bash
python3 scripts/train_casper_outcome_surrogate.py \
  --logs-dir logs \
  --prompt-style realtime_motion \
  --output results/casper_offline/casper_surrogate.joblib \
  --metrics-output results/casper_offline/casper_surrogate_metrics.json \
  --dataset-output results/casper_offline/casper_surrogate_dataset.csv
```

`--logs-dir` pairs prediction and trial files by timestamp. Explicit `--run`
pairs remain available when a session used nonstandard filenames.

Validation is split by quantized layout fingerprint, not by prediction row.
The model predicts correct confidence, wrong confidence, no decision, and
backend latency. It also fits a standardized Ledoit-Wolf Mahalanobis detector
on training features only. Its default trust threshold is the 99th percentile
of training-set distances. After reporting grouped holdout metrics, the
deployment surrogate and deployment OOD detector are refit on all observed
layouts; the held-out scores are not recomputed from that deployment model.
The metrics file also reports four-fold layout-grouped cross-validation, which
is the primary surrogate-quality number; a single holdout can omit one outcome
class when only a few layouts are available.

### 2.3 Search using the surrogate

```bash
BASELINE_LAYOUT=$(ls -t results/casper_layout_calibration/unoptimized_*_layout.json | head -n 1)

python3 scripts/optimize_casper_layout_offline.py \
  --objective-mode surrogate \
  --input-layout "$BASELINE_LAYOUT" \
  --trajectory-library results/casper_offline/trajectory_library.jsonl \
  --surrogate-model results/casper_offline/casper_surrogate.joblib \
  --samples 5000 \
  --output-layout results/casper_offline/layout_seed7201.json \
  --shortlist-output results/casper_offline/layout_shortlist_seed7201.json \
  --output-image results/casper_offline/layout_seed7201.png \
  --history-output results/casper_offline/layout_seed7201_history.csv
```

The search rejects layouts that violate the manual-label safe inset, object
clearance, plate clearance, workspace bounds, or maximum displacement before
calling the surrogate. For OOD control, it measures the baseline layout first,
then rejects candidates whose Mahalanobis mean, P95, maximum, or threshold
exceedance rate is worse than that physically observed baseline beyond a small
tolerance. Distances beyond the learned training threshold also receive a
continuous objective penalty. Use OOD overrides only for documented
sensitivity analysis; do not disable the trust-region check for final search.
The optimizer additionally measures disagreement across ensemble trees and
rejects candidates whose epistemic uncertainty is materially worse than the
physical baseline.
It also measures each plate/start-to-target approach corridor. A candidate may
not contain more intermediate-object corridor crossings than the input layout,
and the objective penalizes both crossing count and penetration depth. This
explicit guard prevents the learned surrogate from rewarding a layout whose
path to a distant target passes through a nearer candidate.
The recorded trajectory primitives are checked separately after transplanting:
the final observed endpoint should not be closer to a distractor than to the
intended target, and the curved path should preserve clearance from distractor
regions. Both rates are baseline-anchored hard gates and objective terms. This
catches lateral motion and truncated demonstrations that an ideal straight-line
corridor misses.
When `--shortlist-output` is supplied, it also writes the best trusted layouts
after filtering near-duplicates by RMS object displacement. Treat these as
proposals: replay the real fixed prompt/model on the shortlist before selecting
a physical layout.

## 3. Render finalists for real-VLM validation

```bash
python3 scripts/render_counterfactual_casper_replay.py \
  --trajectory-library results/casper_offline/trajectory_library.jsonl \
  --layout-json results/casper_offline/layout_seed7201.json \
  --output results/casper_offline/layout_seed7201_replay.jsonl \
  --frame-dir results/casper_offline/layout_seed7201_frames
```

The replay JSONL can be passed to the existing CASPER evaluator and VLM
backend. Cache these calls and use them only for top-ranked layouts.

Successful replay predictions can be fed back into surrogate training without
fabricating trial timestamps:

```bash
python3 scripts/train_casper_outcome_surrogate.py \
  --logs-dir logs \
  --replay-run results/casper_offline/baseline_vlm_predictions.jsonl results/casper_offline/baseline_unoptimized_replay.jsonl \
  --replay-run results/casper_offline/optimized_vlm_predictions.jsonl results/casper_offline/layout_seed7303_enhanced_replay.jsonl \
  --prompt-style realtime_motion \
  --output results/casper_offline/casper_surrogate_active.joblib \
  --metrics-output results/casper_offline/casper_surrogate_active_metrics.json
```

API/auth/network failures are excluded rather than treated as VLM abstentions.

## Acceptance gate

Do not move a generated layout to the physical table unless it passes:

- lower analytical objective than the baseline;
- improved worst-target and 10th-percentile visual-motion margins;
- optional real-VLM replay that does not regress against the baseline;
- manual-label camera-region preflight;
- object and plate clearance checks;
- a final physical baseline-versus-optimized comparison.

## Explainable CASPER Layout Objective

The default optimizer no longer requires a learned outcome surrogate. In
`--objective-mode analytical`, it optimizes geometric evidence that is visible
to the CASPER prompt: the semantic object map and the end-effector motion
history. The learned surrogate remains available through
`--objective-mode surrogate` for reproducing earlier experiments.

For layout \(L\), intended target \(g_i\), robust start sample \(s\), and early
motion fraction \(\alpha\), the idealized observation point is

\[
x_i^\alpha = s + \alpha(g_i-s).
\]

Version 2 scores every candidate \(g\) from the same partial trajectory. Its
candidate score is

\[
S_g(t) = w_A A_g(t) + w_P P_g(t) + q(t)w_E E_g(t) - w_C C_g,
\]

where \(A_g\) is motion-to-target alignment, \(P_g\) is normalized progress
toward the candidate, \(E_g\) is negative endpoint distance, and \(C_g\) is
approach-corridor intrusion. The displacement gate

\[
q(t)=\min(1,\|x_t-s\|/d_{gate})
\]

prevents a nearby object from receiving endpoint evidence before the user has
moved. The score margin is retained as a diagnostic:

\[
M_i(t)=S_{g_i}(t)-\max_{j\ne i}S_{g_j}(t).
\]

The optimization belief uses every active candidate rather than only the
strongest distractor:

\[
p(g_i\mid t)=\frac{\exp S_{g_i}(t)}
                   {\sum_{j\in G_t}\exp S_{g_j}(t)}.
\]

The first separable progress is the earliest tested \(\alpha\) for which the
intended target probability reaches `--required-target-probability`. The
objective also penalizes normalized categorical entropy. Therefore an
initially dense seven-candidate scene is harder than a later stage with fewer
active candidates, even when the best-distractor margin is unchanged. The
optimizer samples from 5% of the idealized approach by default so that it
rewards early evidence.

The original endpoint evidence margin is retained as a diagnostic and terminal
geometry constraint:

\[
m_i^\alpha = \min_{j \ne i}\|x_i^\alpha-g_j\|
              - \|x_i^\alpha-g_i\| - 2\epsilon_p,
\]

where \(\epsilon_p\) is the physical placement tolerance. Positive margin
means the correct target is geometrically better supported than every
distractor. The first separable progress is the earliest tested \(\alpha\) for
which this margin exceeds the configured requirement.

The objective also penalizes insufficient angular separation between target
rays, object intrusion into target approach corridors, insufficient visual
surface clearance, and excessive travel distance. Scores are evaluated from
the plate center and deterministic samples on the plate/start region boundary.
Both distributional terms (the 10th percentile) and worst-target terms are
included so that improving easy objects cannot hide an ambiguous target.
The configured robust visual clearance is also enforced as a hard feasibility
constraint; the search cannot trade labelability away for a better trajectory
score.

Pass `--samples 0` to evaluate and render an existing layout without generating
or accepting any search proposals.

For a sequential task, pass the intended target order explicitly, for example
`--target-sequence 30,34,31,35`. The analytical evaluator removes each completed
target from later active candidate sets. Objects that are not in the target
sequence remain as distractors throughout the task.

## Physical score calibration

`calibrate_casper_motion_score.py` joins online predictions to their physical
pick-trial windows, keeps only predictions published before commitment, and
fits non-negative weights to the VLM's actual candidate choices. Validation is
leave-one-run-out rather than a random prediction-row split.

```bash
python3 scripts/calibrate_casper_motion_score.py \
  --run run_a:logs/casper_online_predictions_A.jsonl:logs/user_study_trials_A.jsonl \
  --run run_b:logs/casper_online_predictions_B.jsonl:logs/user_study_trials_B.jsonl \
  --output-dir results/casper_score_calibration
```

The script also calibrates the intended-target score-margin threshold on
held-out predictions. Calibrated weights must first be validated with replayed
physical trajectory primitives. They should not be used to launch a global
layout search while the optimizer still assumes ideal straight-line motion.

## Physical trajectory replay

Build a goal-normalized trajectory library from observation logs, then replay
the same primitives through every candidate layout:

```bash
python3 scripts/evaluate_casper_trajectory_replay.py \
  --layout baseline:results/baseline_layout.json \
  --layout optimized:results/optimized_layout.json \
  --physical-trial baseline:results/baseline_trial_analysis.csv \
  --physical-trial optimized:results/optimized_trial_analysis.csv \
  --trajectory-library results/physical_trajectories.jsonl \
  --calibration-json results/casper_motion_score_calibration.json \
  --target-sequence 30,34,31,35 \
  --output-dir results/casper_trajectory_replay
```

Replay rotates and scales each physical trajectory into the evaluated layout,
uses the calibrated target-probability threshold at every trajectory sample,
quantizes the first crossing to the online trigger interval, and adds API
latency. A missed crossing remains explicit and receives a configurable
decision-time penalty.

The optimizer minimizes

\[
J(L) = w_p\bar\alpha_{sep} + w_w\max_i\bar\alpha_{sep,i}
     + w_b P_{belief} + w_h H_{90}
     + w_a P_{angle} + w_e P_{endpoint}
     + w_c P_{corridor} + w_v P_{visual} + w_d C_{travel}.
\]

All raw metrics and individual weighted penalties are written into the output
JSON. This makes the objective auditable and supports weight ablations without
calling a VLM or fitting a surrogate.
