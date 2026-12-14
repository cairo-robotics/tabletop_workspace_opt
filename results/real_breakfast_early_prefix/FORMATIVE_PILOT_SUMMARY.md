# Real-Robot Breakfast Layout Pilot

## Summary

An IRB-approved, two-participant formative pilot tested whether workspace layout changes the intent information available during natural joystick-controlled reaching. Each participant completed one reach toward each of three breakfast targets in an unoptimized baseline layout and a task-conditioned optimized layout. The primary analysis used early trajectory prefixes rather than final task outcome.

Both participants showed the same paired trend. At 2 seconds after the first meaningful joystick input, accuracy increased from 2/3 targets in the baseline layout to 3/3 targets in the optimized layout. Across the six participant–target trials, mean true-goal probability increased from 0.477 to 0.768 and mean confidence margin increased from 0.112 to 0.543. The same conclusion held after normalizing by end-effector displacement at 10 cm.

These results are preliminary descriptive evidence, not a population-level human-subject conclusion.

## Problem and hypothesis

The simulation results predict that task-conditioned workspace geometry can make a user's intended target easier to infer from early control input. A real-robot test is needed because natural joystick motion may contain reaction delay, directional error, pauses, and corrections that are absent or simplified in simulation.

**Hypothesis.** For the same participant and targets, the optimized layout will provide stronger early intent evidence than the unoptimized baseline, reflected in higher top-goal accuracy, higher true-goal probability, larger confidence margin, and earlier correct confidence.

## Experimental setup

- **Participants:** 2
- **Robot:** Sawyer with joystick shared-control interface
- **Task:** Reach naturally toward one of three breakfast objects
- **Targets:** Cheerios, Froot Loops, and chocolate
- **Conditions:** unoptimized baseline and task-conditioned optimized layout
- **Design:** within-participant paired comparison
- **Order:** P1 completed baseline then optimized; P2 completed optimized then baseline
- **Trials analyzed:** 12 total, comprising 2 participants × 2 layouts × 3 targets
- **Intent decoder:** Boltzmann/MAP evidence model with fixed parameters across layouts
- **Start state:** common robot home/start pose
- **Target geometry:** measured from the recorded AprilTag grasp poses in each session

Participants were instructed to move naturally toward the designated target rather than attempting to manipulate the displayed intent probability. Trial timing began at the first joystick input exceeding the activity threshold. Returning the robot home occurred outside the analyzed trial.

## Analysis

Each complete natural trajectory was analyzed offline at fixed early prefixes:

- time prefixes of 0.5, 1.0, and 2.0 seconds after the first meaningful joystick input;
- displacement prefixes of 3, 5, and 10 cm from the common start;
- recomputed first-correct-confidence (FCC), using a confidence threshold of 0.60;
- wrong-confident behavior and target-direction error as diagnostic measures.

The principal metrics were top-goal accuracy, probability assigned to the intended target, and the intended target's margin over its strongest competitor.

## Primary result: 2-second early prefix

| Participant | Layout | Accuracy | Mean true-goal probability | Mean margin |
|---|---|---:|---:|---:|
| P1 | Baseline | 66.7% | 0.570 | 0.214 |
| P1 | Optimized | **100%** | **0.754** | **0.515** |
| P2 | Baseline | 66.7% | 0.384 | 0.009 |
| P2 | Optimized | **100%** | **0.782** | **0.570** |

Both participants improved by 33.3 percentage points in early top-goal accuracy. The paired increase in true-goal probability was +0.184 for P1 and +0.398 for P2; the paired increase in confidence margin was +0.300 and +0.561, respectively.

Aggregated descriptively across the six target trials per layout:

| Metric at 2 s | Baseline | Optimized | Difference |
|---|---:|---:|---:|
| Top-goal accuracy | 66.7% (4/6) | **100% (6/6)** | +33.3 pp |
| Mean true-goal probability | 0.477 | **0.768** | +0.291 |
| Mean confidence margin | 0.112 | **0.543** | +0.431 |

**Quick conclusion.** The optimized-layout advantage appeared for both participants rather than being driven by only one operator.

## Target-level result at 2 seconds

| Participant | Target | Baseline probability | Optimized probability | Outcome change |
|---|---|---:|---:|---|
| P1 | Froot Loops | 0.647 | **0.958** | correct → correct |
| P1 | Cheerios | 0.432 | **0.627** | wrong → correct |
| P1 | Chocolate | 0.632 | **0.676** | correct → correct |
| P2 | Froot Loops | 0.317 | **0.980** | wrong → correct |
| P2 | Cheerios | 0.449 | **0.622** | correct → correct |
| P2 | Chocolate | 0.386 | **0.744** | correct → correct |

The largest qualitative gains occurred for targets that were ambiguous in the participant's baseline workspace: Cheerios for P1 and Froot Loops for P2.

**Quick conclusion.** Optimization did not merely increase confidence for an already easy target; it corrected the target-specific baseline error for each participant.

## Robustness across time prefixes

| Prefix | Baseline accuracy | Optimized accuracy | Baseline probability | Optimized probability | Baseline margin | Optimized margin |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 s | 66.7% | **100%** | 0.423 | **0.647** | 0.068 | **0.350** |
| 1.0 s | 66.7% | **83.3%** | 0.448 | **0.587** | 0.106 | **0.267** |
| 2.0 s | 66.7% | **100%** | 0.477 | **0.768** | 0.112 | **0.543** |

The 1-second accuracy is not perfectly monotonic because one optimized Froot Loops trajectory briefly favored a competitor during a natural correction. True-goal probability and margin nevertheless remained higher in the optimized condition at every evaluated time prefix.

**Quick conclusion.** The favorable trend is not unique to a hand-selected 2-second endpoint.

## Robustness to movement speed

Time-prefix comparisons can be affected by how quickly a participant moves. We therefore repeated the analysis at fixed end-effector displacements.

| Prefix | Baseline accuracy | Optimized accuracy | Baseline probability | Optimized probability | Baseline margin | Optimized margin |
|---|---:|---:|---:|---:|---:|---:|
| 3 cm | 83.3% | **100%** | 0.430 | **0.649** | 0.080 | **0.362** |
| 5 cm | 83.3% | **100%** | 0.440 | **0.656** | 0.096 | **0.376** |
| 10 cm | 66.7% | **100%** | 0.454 | **0.734** | 0.108 | **0.495** |

At 10 cm, P1's true-goal probability increased by +0.204 and P2's by +0.357. Both participants improved from 66.7% to 100% accuracy.

**Quick conclusion.** The observed advantage cannot be explained only by different movement speeds between layout conditions.

## First correct confidence

Using a recomputed confidence threshold of 0.60, correct confidence was reached in 3/6 baseline trials and 6/6 optimized trials. In particular, neither participant's baseline Cheerios trajectory reached correct confidence, whereas both optimized Cheerios trajectories did so at approximately 1.21 and 1.17 seconds.

FCC values should be interpreted cautiously in this small pilot because brief probability crossings can occur during natural corrections. The continuous probability and margin results are therefore treated as the more stable primary evidence.

**Quick conclusion.** Optimized geometry increased not only final prefix accuracy but also the coverage of trials in which reliable correct confidence emerged.

## Interpretation

The pilot supports the intended mechanism: workspace layout changes the early evidence generated during natural user motion, and the optimized condition made that evidence easier for the fixed decoder to interpret. The agreement between time-normalized and displacement-normalized analyses makes a simple speed explanation less likely.

The pilot also exposed an important feasibility requirement. An earlier nominal optimized placement positioned the Froot Loops grasp target only about 1.8 cm from the start pose and was excluded as a degenerate real-workspace configuration. The retained optimized sessions used a nondegenerate placement, but Froot Loops remained closer to the start than the other targets. Future layout selection should explicitly constrain grasp/pregrasp clearance from the full start region.

## Limitations

1. Only two participants were tested, with one trajectory per target and layout.
2. The results support a paired descriptive trend but do not justify population-level significance claims.
3. Objects were manually placed; measured grasp poses varied somewhat between sessions. Analyses should use the recorded geometry rather than assuming identical nominal coordinates.
4. Participants were laboratory members familiar with robotic systems and may not represent assistive-robot users.
5. The pilot evaluates early intent inference, not complete grasp-and-pour task success.
6. The MAP decoder is only one downstream interpretation of the recorded motion. The controlled simulation remains the primary evidence for transfer across shared-autonomy mechanisms.

## Recommended paper framing

> In an IRB-approved two-participant formative real-robot pilot, both participants exhibited higher early-intent accuracy, true-goal probability, and confidence margin in the optimized workspace. The advantage was consistent at fixed time and end-effector-displacement prefixes. These results provide preliminary evidence that the simulation trend persists under natural joystick motion, but they are reported descriptively rather than as a population-level human-subject conclusion.

## Data and analysis artifacts

### Analysis script

- `scripts/analyze_real_breakfast_early_prefix.py`

### P1

- Baseline: `results/real_breakfast_early_prefix/baseline_random_031/`
- Optimized: `results/real_breakfast_early_prefix/optimized_rerun/`

### P2

- Baseline: `results/real_breakfast_early_prefix/baseline_friend_pilot/`
- Optimized: `results/real_breakfast_early_prefix/optimized_friend_pilot/`

Each result directory contains trial-level metrics, time-prefix metrics, displacement-prefix metrics, summary CSV files, and a PDF/PNG summary figure.
