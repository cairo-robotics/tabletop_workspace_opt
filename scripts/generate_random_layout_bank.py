#!/usr/bin/env python3
"""Generate physically feasible random unoptimized layouts for layout studies."""

import argparse
import copy
import json
import math
import os

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def distance(first, second):
    return math.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))


def sample_layout(rng, ids, radii, bounds, center_bounds, plate_xy,
                  plate_radius, clearance, plate_clearance, max_attempts):
    positions = {}
    for candidate_id, radius in zip(ids, radii):
        for _ in range(max_attempts):
            x_low = max(bounds["x"][0] + radius, center_bounds["x"][0])
            x_high = min(bounds["x"][1] - radius, center_bounds["x"][1])
            y_low = max(bounds["y"][0] + radius, center_bounds["y"][0])
            y_high = min(bounds["y"][1] - radius, center_bounds["y"][1])
            if x_low > x_high or y_low > y_high:
                raise ValueError(
                    "center reach bounds do not overlap the tabletop bounds")
            xy = np.asarray([
                rng.uniform(x_low, x_high),
                rng.uniform(y_low, y_high),
            ])
            if distance(xy, plate_xy) < plate_radius + radius + plate_clearance:
                continue
            valid = True
            for other_index, other_id in enumerate(ids[:len(positions)]):
                if distance(xy, positions[other_id]) < radius + radii[other_index] + clearance:
                    valid = False
                    break
            if valid:
                positions[candidate_id] = xy.tolist()
                break
        else:
            return None
    return positions


def layout_diagnostics(positions, ids, radii, start_xy):
    clearances = []
    for first_index, first_id in enumerate(ids):
        for second_index in range(first_index + 1, len(ids)):
            second_id = ids[second_index]
            clearances.append(
                distance(positions[first_id], positions[second_id])
                - radii[first_index] - radii[second_index])
    distances = [distance(start_xy, positions[candidate_id]) for candidate_id in ids]
    return {
        "min_surface_clearance_m": float(min(clearances)),
        "mean_start_distance_m": float(np.mean(distances)),
        "max_start_distance_m": float(max(distances)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--clearance-m", type=float, default=0.012)
    parser.add_argument("--plate-radius-m", type=float, default=0.09)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--max-attempts", type=int, default=10000)
    parser.add_argument("--center-x-min", type=float, default=None)
    parser.add_argument("--center-x-max", type=float, default=None)
    parser.add_argument("--center-y-min", type=float, default=None)
    parser.add_argument("--center-y-max", type=float, default=None)
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "random_layouts_7cm_v1"))
    args = parser.parse_args()
    with open(args.template, encoding="utf-8") as handle:
        template = json.load(handle)
    ids = [str(value) for value in template["candidate_ids"]]
    radii = [float(value) for value in template["radii_m"]]
    names = list(template["object_names"])
    bounds = template["bounds"]
    center_bounds = {
        "x": [
            float(args.center_x_min) if args.center_x_min is not None else float(bounds["x"][0]),
            float(args.center_x_max) if args.center_x_max is not None else float(bounds["x"][1]),
        ],
        "y": [
            float(args.center_y_min) if args.center_y_min is not None else float(bounds["y"][0]),
            float(args.center_y_max) if args.center_y_max is not None else float(bounds["y"][1]),
        ],
    }
    start_xy = template.get("start_xy") or template["plate_xy"]
    plate_xy = template.get("plate_xy") or start_xy
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "count": args.count,
        "canonical_radii_m": radii,
        "clearance_m": args.clearance_m,
        "plate_radius_m": args.plate_radius_m,
        "plate_clearance_m": args.plate_clearance_m,
        "center_reach_bounds": center_bounds,
        "layouts": [],
    }
    for index in range(args.count):
        sampled = sample_layout(
            rng, ids, radii, bounds, center_bounds, plate_xy, args.plate_radius_m,
            args.clearance_m, args.plate_clearance_m, args.max_attempts)
        if sampled is None:
            raise RuntimeError("could not sample layout {}".format(index))
        payload = copy.deepcopy(template)
        payload["layout_id"] = "random_7cm_{:03d}".format(index)
        payload["method"] = "uniform_random_physical_feasible"
        payload["seed"] = int(args.seed + index)
        payload["initial_positions"] = {
            candidate_id: {"object_name": name, "xy": sampled[candidate_id]}
            for candidate_id, name in zip(ids, names)
        }
        diagnostics = layout_diagnostics(sampled, ids, radii, start_xy)
        payload["random_layout_diagnostics"] = diagnostics
        filename = "random_layout_{:03d}.json".format(index)
        path = os.path.join(args.output_dir, filename)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        manifest["layouts"].append({"layout_id": payload["layout_id"], "file": filename,
                                    "diagnostics": diagnostics})
    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(json.dumps({"count": args.count, "manifest": os.path.abspath(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
