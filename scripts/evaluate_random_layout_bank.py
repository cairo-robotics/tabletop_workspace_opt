#!/usr/bin/env python3
"""Screen a random baseline-layout bank against one fixed optimized layout."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=os.path.join(
        PROJECT_ROOT, "results", "random_layouts_7cm_v1", "manifest.json"))
    parser.add_argument("--episodes-per-goal", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--noise-profile", default="realistic")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--max-layouts", type=int, default=0,
                        help="Optional prefix length for smoke tests; <=0 uses the full bank.")
    parser.add_argument("--layout-ids", default="",
                        help="Optional comma-separated layout IDs, in the desired output order.")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Number of layouts to evaluate concurrently.")
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "random_layout_screen_7cm_v1"))
    args = parser.parse_args()
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
    os.makedirs(args.output_dir, exist_ok=True)
    all_items = manifest["layouts"]
    if args.layout_ids:
        requested = [value.strip() for value in args.layout_ids.split(",") if value.strip()]
        by_id = {item["layout_id"]: item for item in all_items}
        missing = [layout_id for layout_id in requested if layout_id not in by_id]
        if missing:
            parser.error("Unknown layout IDs: {}".format(", ".join(missing)))
        layout_items = [by_id[layout_id] for layout_id in requested]
    else:
        layout_items = all_items[:args.max_layouts] if args.max_layouts > 0 else all_items

    def evaluate(index_item):
        index, item = index_item
        layout_path = os.path.join(manifest_dir, item["file"])
        run_dir = os.path.join(args.output_dir, item["layout_id"])
        command = [
            sys.executable, os.path.join(PROJECT_ROOT, "scripts", "compare_headless_sa_layouts.py"),
            "--layout-json", layout_path,
            "--episodes-per-goal", str(args.episodes_per_goal),
            "--seed", str(args.seed + index * 1000000),
            "--noise-profile", args.noise_profile,
            "--policies", "bayesian,pomdp",
            "--bootstrap-samples", str(args.bootstrap_samples),
            "--output-dir", run_dir,
        ]
        print("[{}/{}] {}".format(index + 1, len(layout_items), item["layout_id"]),
              flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True, stdout=subprocess.DEVNULL)
        with open(os.path.join(run_dir, "comparison.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        item_rows = []
        for policy in ("bayesian", "pomdp"):
            baseline = report["summary"]["baseline"][policy]
            optimized = report["summary"]["optimized"][policy]
            effect = report["paired_bootstrap_optimized_over_baseline"][policy]
            item_rows.append({
                "layout_id": item["layout_id"], "policy": policy,
                "baseline_success": baseline["mean_grasp_success"],
                "optimized_success": optimized["mean_grasp_success"],
                "success_improvement": effect["grasp_success"]["mean"],
                "success_ci95_low": effect["grasp_success"]["ci95_low"],
                "success_ci95_high": effect["grasp_success"]["ci95_high"],
                "baseline_collision": baseline["mean_wrong_object_collision"],
                "optimized_collision": optimized["mean_wrong_object_collision"],
                "min_surface_clearance_m": item["diagnostics"]["min_surface_clearance_m"],
                "mean_start_distance_m": item["diagnostics"]["mean_start_distance_m"],
                "report": os.path.relpath(os.path.join(run_dir, "comparison.json"), args.output_dir),
            })
        return index, item_rows

    indexed_items = list(enumerate(layout_items))
    if args.jobs > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            completed = list(executor.map(evaluate, indexed_items))
    else:
        completed = [evaluate(index_item) for index_item in indexed_items]
    rows = [row for _, item_rows in sorted(completed) for row in item_rows]
    summary = {
        "schema_version": 1, "manifest": os.path.abspath(args.manifest),
        "noise_profile": args.noise_profile, "episodes_per_goal": args.episodes_per_goal,
        "layout_count": len(layout_items), "layout_ids": [item["layout_id"] for item in layout_items],
        "jobs": args.jobs, "results": rows, "aggregate": {},
    }
    for policy in ("bayesian", "pomdp"):
        selected = [row for row in rows if row["policy"] == policy]
        improvements = np.asarray([row["success_improvement"] for row in selected])
        summary["aggregate"][policy] = {
            "mean_baseline_success": float(np.mean([row["baseline_success"] for row in selected])),
            "mean_optimized_success": float(np.mean([row["optimized_success"] for row in selected])),
            "mean_success_improvement": float(np.mean(improvements)),
            "min_layout_success_improvement": float(np.min(improvements)),
            "max_layout_success_improvement": float(np.max(improvements)),
            "layouts_with_positive_improvement": int(np.sum(improvements > 0.0)),
        }
    output = os.path.join(args.output_dir, "random_layout_summary.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps({"aggregate": summary["aggregate"], "output": os.path.abspath(output)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
