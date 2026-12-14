#!/usr/bin/env python3
"""Generate leakage-controlled trajectories for a held-out learned decoder.

Layouts are split before episodes are generated.  Named baseline/optimized/
general-observability layouts are evaluation-only and never enter training or
validation.  The recorded features are raw state, joystick velocity, executed
displacement, and raw candidate coordinates; no decoder or optimizer feature is
stored as model input.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_headless_sa_layouts import make_config  # noqa: E402
from shared_autonomy.headless_virtual_user_sim import (  # noqa: E402
    KinematicBackend,
    TemplateUser,
    config_dict,
    legacy_layout_to_headless,
)


DEFAULT_MANIFEST = ROOT / "results" / "environment_observability_layouts_v1" / "manifest.json"
DEFAULT_OUTPUT = ROOT / "results" / "learned_intent_decoder_v1" / "dataset"
GENERAL_LAYOUT_ID = "random_7cm_037"
NAMED_LAYOUTS = {
    "naive_two_rows": (
        ROOT / "results" / "sandwich_layout_naive_lineup_score.json",
        "initial_positions",
    ),
    "current_optimized": (
        ROOT / "results" / "sandwich_layout_local_angle_repair_seed6231.json",
        "optimized_positions",
    ),
    "general_observability": (
        ROOT / "results" / "environment_observability_layouts_v1" / "random_layout_037.json",
        "initial_positions",
    ),
}
START_OFFSETS_M = (
    (0.00, 0.00),
    (0.02, 0.00),
    (-0.02, 0.00),
    (0.00, 0.02),
    (0.00, -0.02),
)


def load_random_bank(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layouts = []
    for manifest_index, item in enumerate(manifest["layouts"]):
        path = (manifest_path.parent / item["file"]).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        layouts.append({
            "layout_id": str(item["layout_id"]),
            "layout": legacy_layout_to_headless(payload, "initial_positions"),
            "source": str(path),
            "position_key": "initial_positions",
            "manifest_index": int(manifest_index),
        })
    return manifest, layouts


def load_named_layouts():
    layouts = []
    for manifest_index, (layout_id, (path, key)) in enumerate(NAMED_LAYOUTS.items(), start=1000):
        payload = json.loads(path.read_text(encoding="utf-8"))
        layout = legacy_layout_to_headless(payload, key)
        layout["layout_id"] = layout_id
        layouts.append({
            "layout_id": layout_id,
            "layout": layout,
            "source": str(path.resolve()),
            "position_key": key,
            "manifest_index": int(manifest_index),
        })
    return layouts


def split_layouts(layouts, seed):
    usable = [row for row in layouts if row["layout_id"] != GENERAL_LAYOUT_ID]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(usable))
    shuffled = [usable[int(index)] for index in order]
    count = len(shuffled)
    train_count = int(round(0.70 * count))
    validation_count = int(round(0.15 * count))
    if train_count + validation_count >= count:
        validation_count = max(1, count - train_count - 1)
    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count:train_count + validation_count],
        "heldout_test": shuffled[train_count + validation_count:],
    }


def simulate_early_trajectory(layout_row, target_index, repetition, seed, config, observation_sec):
    layout = copy.deepcopy(layout_row["layout"])
    nominal_start = np.asarray(layout["start_pose"][:2], dtype=float)
    offset = np.asarray(START_OFFSETS_M[repetition % len(START_OFFSETS_M)], dtype=float)
    requested_start = nominal_start + offset
    layout["start_pose"][0] = float(requested_start[0])
    layout["start_pose"][1] = float(requested_start[1])

    rng = np.random.default_rng(seed)
    backend = KinematicBackend(layout, config, rng)
    user = TemplateUser(None, rng, config)
    actual_start = backend.state.copy()
    user.reset(actual_start)
    candidate_xy = backend.pregrasp_xy.copy()
    intended_goal = candidate_xy[target_index]
    steps = max(2, int(math.ceil(float(observation_sec) / float(config.dt))))

    states = []
    joystick = []
    displacement = []
    timestamps = []
    for step in range(steps):
        elapsed = float(step) * float(config.dt)
        before = backend.state.copy()
        user_velocity = user.intent_velocity(before, intended_goal, elapsed)
        backend.apply_velocity(user_velocity)
        after = backend.state.copy()
        states.append(before)
        joystick.append(user_velocity)
        displacement.append(after - before)
        timestamps.append(float(step + 1) * float(config.dt))

    # Random candidate ordering prevents a semantic target-index prior.  The
    # same shared candidate scorer is later applied to every position.
    permutation = rng.permutation(len(candidate_xy))
    permuted_target = int(np.flatnonzero(permutation == int(target_index))[0])
    object_ids = [str(item["id"]) for item in layout["objects"]]
    episode_id = "{}__goal-{}__rep-{:03d}__seed-{}".format(
        layout_row["layout_id"], object_ids[target_index], repetition, seed)
    return {
        "state_xy": np.asarray(states, dtype=np.float32),
        "joystick_xy": np.asarray(joystick, dtype=np.float32),
        "displacement_xy": np.asarray(displacement, dtype=np.float32),
        "time_sec": np.asarray(timestamps, dtype=np.float32),
        "candidate_xy": np.asarray(candidate_xy[permutation], dtype=np.float32),
        "candidate_mask": np.ones(len(candidate_xy), dtype=np.bool_),
        "candidate_ids": np.asarray([object_ids[int(index)] for index in permutation]),
        "target_index": np.int64(permuted_target),
        "intended_goal_id": object_ids[target_index],
        "episode_id": episode_id,
        "layout_id": layout_row["layout_id"],
        "layout_source": layout_row["source"],
        "requested_start_xy": requested_start.astype(np.float32),
        "actual_start_xy": actual_start.astype(np.float32),
        "simulation_seed": np.int64(seed),
        "repetition": np.int64(repetition),
        "original_target_index": np.int64(target_index),
    }


def save_split(path: Path, split_name, layout_rows, trajectories_per_target,
               seed_base, config, observation_sec, paired_across_layouts=False):
    records = []
    for layout_offset, layout_row in enumerate(layout_rows):
        object_count = len(layout_row["layout"]["objects"])
        for target_index in range(object_count):
            for repetition in range(trajectories_per_target):
                seed = int(
                    seed_base
                    + (0 if paired_across_layouts else int(layout_row["manifest_index"]) * 1_000_000)
                    + target_index * 10_000
                    + repetition
                )
                records.append(simulate_early_trajectory(
                    layout_row, target_index, repetition, seed, config, observation_sec))
        print("{}: {}/{} layouts ({})".format(
            split_name, layout_offset + 1, len(layout_rows), layout_row["layout_id"]),
            flush=True)
    if not records:
        raise ValueError("split {} has no generated records".format(split_name))

    arrays = {
        key: np.stack([row[key] for row in records])
        for key in (
            "state_xy", "joystick_xy", "displacement_xy", "time_sec",
            "candidate_xy", "candidate_mask", "candidate_ids",
            "requested_start_xy", "actual_start_xy",
        )
    }
    for key in (
        "target_index", "simulation_seed", "repetition", "original_target_index",
        "intended_goal_id", "episode_id", "layout_id", "layout_source",
    ):
        arrays[key] = np.asarray([row[key] for row in records])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {
        "file": str(path.resolve()),
        "episodes": len(records),
        "layouts": len(layout_rows),
        "layout_ids": [row["layout_id"] for row in layout_rows],
        "trajectories_per_target": int(trajectories_per_target),
        "steps_per_trajectory": int(arrays["state_xy"].shape[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--split-seed", type=int, default=20261105)
    parser.add_argument("--simulation-seed", type=int, default=2026110500)
    parser.add_argument("--trajectories-per-target", type=int, default=30)
    parser.add_argument("--observation-sec", type=float, default=3.0)
    parser.add_argument("--noise-profile", default="realistic")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest, random_layouts = load_random_bank(manifest_path)
    splits = split_layouts(random_layouts, args.split_seed)
    named = load_named_layouts()

    full_layout_ids = {
        split: [row["layout_id"] for row in rows] for split, rows in splits.items()
    }
    if any(set(full_layout_ids[a]) & set(full_layout_ids[b])
           for a, b in (("train", "validation"), ("train", "heldout_test"),
                        ("validation", "heldout_test"))):
        raise RuntimeError("layout-level splits overlap")
    if GENERAL_LAYOUT_ID in set().union(*[set(values) for values in full_layout_ids.values()]):
        raise RuntimeError("general-observability layout leaked into random split")

    used_splits = splits
    trajectories_per_target = int(args.trajectories_per_target)
    if args.smoke_test:
        used_splits = {
            "train": splits["train"][:4],
            "validation": splits["validation"][:2],
            "heldout_test": splits["heldout_test"][:2],
        }
        named = named[:3]
        trajectories_per_target = min(2, trajectories_per_target)

    config = make_config(args.noise_profile)
    # The dataset uses the generic stochastic user rather than replay from one
    # recorded person.  Every noise component in the realistic profile remains.
    config.template_direction_weight = 0.0
    config.template_perturb_scale = 0.0

    outputs = {}
    for split_index, split in enumerate(("train", "validation", "heldout_test")):
        outputs[split] = save_split(
            output_dir / (split + ".npz"), split, used_splits[split],
            trajectories_per_target,
            args.simulation_seed + split_index * 100_000_000_000,
            config, args.observation_sec)
    outputs["named_evaluation"] = save_split(
        output_dir / "named_evaluation.npz", "named_evaluation", named,
        trajectories_per_target,
        args.simulation_seed + 900_000_000_000,
        config, args.observation_sec, paired_across_layouts=True)

    report = {
        "schema_version": 1,
        "purpose": "held-out learned intent decoder; no decoder feedback to layout optimization",
        "candidate_bank_manifest": str(manifest_path),
        "candidate_bank_count": int(manifest["count"]),
        "excluded_from_random_split": [GENERAL_LAYOUT_ID],
        "full_layout_split": full_layout_ids,
        "full_layout_split_counts": {key: len(value) for key, value in full_layout_ids.items()},
        "used_layout_split": {
            key: [row["layout_id"] for row in value] for key, value in used_splits.items()
        },
        "named_evaluation_layouts": {
            row["layout_id"]: {
                "source": row["source"], "position_key": row["position_key"]
            } for row in named
        },
        "named_evaluation_pairing": {
            "paired_across_layouts": True,
            "pair_key": ["intended_goal_id", "repetition"],
            "shared_conditions": [
                "simulation/noise seed", "target", "start offset", "noise profile"
            ],
            "changed_condition": "workspace layout only",
        },
        "split_seed": int(args.split_seed),
        "simulation_seed": int(args.simulation_seed),
        "smoke_test": bool(args.smoke_test),
        "noise_profile": args.noise_profile,
        "simulation_config": config_dict(config),
        "start_offsets_m": [list(value) for value in START_OFFSETS_M],
        "observation_sec": float(args.observation_sec),
        "feature_contract": {
            "trajectory_features": [
                "raw end-effector xy", "raw joystick xy", "executed displacement xy"
            ],
            "candidate_features": ["raw candidate x", "raw candidate y", "active mask"],
            "candidate_storage": (
                "candidate coordinates are static within an episode and are broadcast "
                "to every timestep by the model"
            ),
            "excluded": [
                "J_obs", "angular separation", "direction margin", "cost-to-go",
                "Bayesian belief", "POMDP belief", "optimizer fitness",
                "nearest-direction prediction", "semantic target one-hot",
            ],
        },
        "outputs": outputs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "manifest": str((output_dir / "manifest.json").resolve()),
        "split_counts": report["full_layout_split_counts"],
        "generated_episodes": {key: value["episodes"] for key, value in outputs.items()},
        "smoke_test": bool(args.smoke_test),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

