#!/usr/bin/env python3
"""Second-task descriptor transfer on constrained breakfast layouts."""

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_headless_sa_layouts import make_config
from envopt.intent_separability import intent_separability_objective
from shared_autonomy.headless_virtual_user_sim import simulate_episode


DEFAULT_CONFIG = ROOT / "config" / "scenes" / "scene_breakfast_3x3.yaml"
DEFAULT_OUTPUT = ROOT / "results" / "breakfast_descriptor_transfer_v1"
PHASE1_START = np.asarray([0.452, 0.160], dtype=float)
START_OFFSETS = tuple(np.asarray(value, dtype=float) for value in
                      ((0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)))
HALF = {"cereal": (0.086, 0.023), "milk": (0.050, 0.030)}
TCP_STANDOFF = 0.130


def sample_layout(rng, candidates):
    for _ in range(10000):
        y = np.sort(rng.uniform(-0.42, 0.42, size=6))
        if np.min(np.diff(y)) < 0.105:
            continue
        y = y[rng.permutation(6)]
        x = rng.uniform(0.59, 0.79, size=6)
        positions = np.column_stack((x, y))
        valid = True
        for i in range(6):
            hxi, hyi = HALF[candidates[i]["template"]]
            if not (0.30 + hxi <= x[i] <= 0.88 - hxi):
                valid = False
            for j in range(i):
                hxj, hyj = HALF[candidates[j]["template"]]
                if (abs(x[i] - x[j]) < hxi + hxj + 0.025
                        and abs(y[i] - y[j]) < hyi + hyj + 0.025):
                    valid = False
                # Separate fixed +x approach corridors in y.
                if abs(y[i] - y[j]) < hyi + hyj + 0.045:
                    valid = False
        if valid:
            return positions
    raise RuntimeError("could not sample feasible breakfast layout")


def make_full_layout(layout_id, candidates, positions):
    objects = []
    for candidate, xy in zip(candidates, positions):
        half_long, _ = HALF[candidate["template"]]
        grasp_xy = [float(xy[0] - half_long - TCP_STANDOFF), float(xy[1])]
        objects.append({
            "id": candidate["name"], "name": candidate["name"],
            "group": candidate["group"], "template": candidate["template"],
            "pose": [float(xy[0]), float(xy[1]), 0.10],
            "pregrasp_pose": [grasp_xy[0], grasp_xy[1], 0.16],
            "radius_m": float(math.hypot(*HALF[candidate["template"]])),
        })
    return {"layout_id": layout_id, "start_pose": [*PHASE1_START, 0.42], "objects": objects}


def active_layout(full, group, start):
    return {
        "layout_id": "{}:{}".format(full["layout_id"], group),
        "start_pose": [float(start[0]), float(start[1]), 0.42],
        "objects": [copy.deepcopy(item) for item in full["objects"] if item["group"] == group],
    }


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def phase_starts(full):
    ingredients = [item for item in full["objects"] if item["group"] == "ingredient"]
    return {
        "ingredient": [PHASE1_START + offset for offset in START_OFFSETS],
        "milk": [np.asarray(item["pregrasp_pose"][:2]) + np.asarray([-0.04, 0.0]) + offset
                 for item in ingredients for offset in START_OFFSETS],
    }


def descriptors(full, prefix_sec=1.5, cvar_alpha=0.20):
    config = make_config("realistic")
    step_m = 0.005
    steps = max(2, int(math.ceil(prefix_sec * config.user_speed_mps / step_m)))
    obs_values, task_values, sep_values = [], [], []
    starts = phase_starts(full)
    for group in ("ingredient", "milk"):
        goals = np.asarray([item["pregrasp_pose"][:2] for item in full["objects"]
                            if item["group"] == group], dtype=float)
        for start in starts[group]:
            directions = goals - start
            for true in range(len(goals)):
                angles = []
                state = start.copy()
                trajectory = []
                for _ in range(steps):
                    trajectory.append(state.copy())
                    delta = goals[true] - state
                    state += unit(delta) * min(step_m, float(np.linalg.norm(delta)))
                for alt in range(len(goals)):
                    if alt == true:
                        continue
                    dot = float(np.clip(np.dot(unit(directions[true]), unit(directions[alt])), -1, 1))
                    angles.append(math.degrees(math.acos(dot)))
                    task_values.append(float(np.mean([
                        np.sum((unit(goals[true] - point) - unit(goals[alt] - point)) ** 2)
                        for point in trajectory])))
                obs_values.append(min(angles))
            sep, _ = intent_separability_objective(
                goals, start, np.linalg.inv(0.1 * np.eye(2)),
                T=50, step_size=0.01, alpha=0.05)
            sep_values.append(float(sep))
    def lower(values):
        ordered = np.sort(np.asarray(values, dtype=float))
        count = max(1, int(math.ceil(cvar_alpha * len(ordered))))
        return float(np.mean(ordered[:count]))
    return {
        "J_obs": float(np.mean(obs_values)),
        "J_task": lower(task_values),
        "J_sep": float(np.min(sep_values)),
    }


def evaluate(full, policy, repetitions, seed_base):
    rows = []
    config = make_config("realistic")
    starts = phase_starts(full)
    for phase_index, group in enumerate(("ingredient", "milk")):
        base_starts = starts[group]
        for start_index, start in enumerate(base_starts):
            layout = active_layout(full, group, start)
            for target in range(3):
                for repetition in range(repetitions):
                    seed = int(seed_base + phase_index * 1_000_000
                               + start_index * 10_000 + target * 100 + repetition)
                    outcome = simulate_episode(layout, target, policy, seed, config)
                    rows.append({
                        "phase": group,
                        "intent_correct": float(outcome["intent_correct"]),
                        "fcc": float(outcome["first_correct_confident_sec"]
                                     if outcome["first_correct_confident_sec"] is not None
                                     else config.max_episode_sec),
                        "wrong_confident_fraction": float(
                            outcome["wrong_confident_steps"]
                            / max(1, len(outcome["log"]))),
                    })
    return {
        "intent_correct": float(np.mean([row["intent_correct"] for row in rows])),
        "fcc": float(np.mean([row["fcc"] for row in rows])),
        "wrong_confident_fraction": float(np.mean([row["wrong_confident_fraction"] for row in rows])),
        "episodes": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--layouts", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    scene = yaml.safe_load(args.config.read_text())["scene"]
    candidates = scene["candidates"]
    baseline_positions = np.asarray([item["xy"] for item in candidates], dtype=float)
    rng = np.random.default_rng(args.seed)
    layouts = [make_full_layout("breakfast_arc_baseline", candidates, baseline_positions)]
    for index in range(args.layouts):
        layouts.append(make_full_layout(
            "breakfast_random_{:03d}".format(index), candidates,
            sample_layout(rng, candidates)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, layout in enumerate(layouts):
        row = {"layout_id": layout["layout_id"], **descriptors(layout)}
        for policy_index, policy in enumerate(("bayesian", "pomdp")):
            outcome = evaluate(layout, policy, args.repetitions,
                               args.seed * 100 + policy_index * 10_000_000)
            row.update({"{}_{}".format(policy, key): value for key, value in outcome.items()})
        rows.append(row)
        (args.output_dir / "layouts").mkdir(exist_ok=True)
        (args.output_dir / "layouts" / "{}.json".format(layout["layout_id"])).write_text(
            json.dumps(layout, indent=2))
        print("breakfast {}/{} {}".format(index + 1, len(layouts), layout["layout_id"]), flush=True)
    with (args.output_dir / "layout_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    random_rows = [row for row in rows if row["layout_id"].startswith("breakfast_random")]
    correlations = []
    for descriptor in ("J_obs", "J_task", "J_sep"):
        for policy in ("bayesian", "pomdp"):
            for metric in ("intent_correct", "fcc", "wrong_confident_fraction"):
                result = spearmanr(
                    [row[descriptor] for row in random_rows],
                    [row["{}_{}".format(policy, metric)] for row in random_rows])
                correlations.append({"descriptor": descriptor, "policy": policy,
                                     "metric": metric, "rho": float(result.statistic),
                                     "pvalue": float(result.pvalue), "n": len(random_rows)})
    report = {"schema_version": 1, "task": "sequential breakfast selection",
              "layout_count": len(random_rows), "repetitions": args.repetitions,
              "correlations": correlations}
    (args.output_dir / "analysis.json").write_text(json.dumps(report, indent=2))
    print(args.output_dir / "analysis.json")


if __name__ == "__main__":
    main()
