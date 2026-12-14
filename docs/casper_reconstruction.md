# CASPER reconstruction for the tabletop study

This implementation follows CASPER Section 3.2 for intent selection while
adapting candidate generation to the closed-set sandwich benchmark.

## Runtime pipeline

1. A deterministic task-constrained candidate generator filters labeled
   objects by the current task phase, gripper-compatible skill, allowed IDs,
   and successful `grasp_complete` history. Intermediate `auto_complete`
   events do not remove an object because they can represent pregrasp arrival.
   An `auto_stalled` attempt resets its motion snippet but keeps the object
   available for retry.
2. End-effector poses are sampled at 10 Hz and retained for up to 100 samples.
3. Each inference request renders six chronological semantic-map frames in a
   fixed table coordinate system. Candidate ID colors and region sizes remain
   stable across frames.
4. Every VLM call must select one listed candidate. Uncertainty is represented
   by disagreement across three parallel calls, not by a per-call `no_intent`
   answer.
5. Assistance is offered when at least two calls agree. VLM inference remains
   in the background while teleoperation continues.

## Difference from original CASPER

Original CASPER uses a first VLM to generate open-world object-skill candidate
pairs. This implementation uses the labeled object registry and task state
instead. It should be described as a task-constrained candidate generator, not
as open-world candidate generation.

This is deliberate for the tabletop comparison: the candidate set is
reproducible, incurs no additional API latency, and is identical across layout
conditions. An open-world extension can run a candidate-generation VLM once
after scene labeling and cache its output; it does not need to run in the
high-rate intent-selection loop.

## Default reproduction settings

- Model: `gpt-4o`
- Parallel calls: 3
- Agreement threshold: 2
- History: 100 poses at 10 Hz, capped at 15 seconds
- Visual sequence: 6 fixed-frame semantic maps
- Wrist image: excluded in `semantic_only` mode
- Pose-drift rejection: disabled; candidate/context generation still rejects
  stale results

## Validation

Run the local regression test with:

```bash
python3 tests/test_casper_reconstruction.py
```

The test checks forced-choice prompting, chronological image order, stable
candidate ordering, and fixed-workspace semantic rendering.
