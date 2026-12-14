#!/usr/bin/env python3
"""Offline learned-Q shadow smoke test using an in-distribution recorded state."""

import argparse
import json
import os
import sys
from time import perf_counter

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from learned_q.model import candidate_actions
from learned_q.online_backend import LearnedQBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.path.join(
        PROJECT_ROOT, "results", "learned_q", "sandwich_goal_q_real_starts.pt"))
    parser.add_argument("--dataset", default=os.path.join(
        PROJECT_ROOT, "results", "learned_q", "sandwich_transitions_100k_real_starts.npz"))
    parser.add_argument("--sample-index", type=int, default=1000)
    parser.add_argument("--output", default=os.path.join(
        PROJECT_ROOT, "results", "learned_q", "shadow_smoke_test.json"))
    args = parser.parse_args()

    backend = LearnedQBackend(args.checkpoint, "cpu", ood_zmax=12.0)
    dataset = np.load(args.dataset, allow_pickle=False)
    base = np.asarray(dataset["states"][args.sample_index], dtype=np.float32)
    schema = backend.state_schema
    ee = base[slice(*schema["ee_position"])].copy()
    objects = base[slice(*schema["objects_relative"])].reshape(backend.max_objects, 4)
    mask = base[slice(*schema["object_mask"])]
    states = []
    for index in np.flatnonzero(mask > 0.5):
        state = base.copy()
        goal = ee + objects[index, :3]
        goal[2] += 0.10
        state[slice(*schema["goal_position"])] = goal
        state[slice(*schema["goal_relative"])] = goal - ee
        states.append(state)
    states = np.asarray(states, dtype=np.float32)
    actions = candidate_actions(
        states[:1], schema, backend.max_action_m, direction_count=8, include_zero=True)[0]
    started = perf_counter()
    costs, diagnostics = backend.evaluate(states, actions)
    elapsed_ms = (perf_counter() - started) * 1000.0
    belief = np.ones(len(states), dtype=np.float64) / len(states)
    expected = belief.dot(costs)
    selected = int(np.argmin(expected))
    report = {
        "status": "ok", "checkpoint": os.path.abspath(args.checkpoint),
        "dataset": os.path.abspath(args.dataset), "sample_index": args.sample_index,
        "goal_count": len(states), "action_count": len(actions),
        "selected_action_index": selected,
        "selected_action_xyz": actions[selected].astype(float).tolist(),
        "selected_expected_q_cost": float(expected[selected]),
        "expected_q_cost_range": [float(np.min(expected)), float(np.max(expected))],
        "wall_latency_ms": float(elapsed_ms), "backend_diagnostics": diagnostics,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
