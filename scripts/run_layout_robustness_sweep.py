#!/usr/bin/env python3
"""Run low/realistic/high paired layout experiments and collect one report."""

import argparse
import json
import os
import subprocess
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-json", default=os.path.join(
        PROJECT_ROOT, "results", "sandwich_layout_canonical_7cm.json"))
    parser.add_argument("--episodes-per-goal", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-dir", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "layout_robustness_7cm_v1"))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    reports = {}
    for offset, profile in enumerate(("low", "realistic", "high")):
        profile_dir = os.path.join(args.output_dir, profile)
        command = [
            sys.executable,
            os.path.join(PROJECT_ROOT, "scripts", "compare_headless_sa_layouts.py"),
            "--layout-json", args.layout_json,
            "--episodes-per-goal", str(args.episodes_per_goal),
            "--seed", str(args.seed + offset * 10000000),
            "--noise-profile", profile,
            "--policies", "bayesian,pomdp",
            "--bootstrap-samples", str(args.bootstrap_samples),
            "--output-dir", profile_dir,
        ]
        print("running {} noise".format(profile), flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        report_path = os.path.join(profile_dir, "comparison.json")
        with open(report_path, encoding="utf-8") as handle:
            reports[profile] = json.load(handle)
    summary = {
        "schema_version": 1,
        "layout_json": os.path.abspath(args.layout_json),
        "episodes_per_goal": args.episodes_per_goal,
        "policies": ["bayesian", "pomdp"],
        "profiles": {},
    }
    for profile, report in reports.items():
        summary["profiles"][profile] = {
            "config": report["config"],
            "summary": report["summary"],
            "paired_bootstrap": report["paired_bootstrap_optimized_over_baseline"],
            "report": os.path.join(profile, "comparison.json"),
            "episodes": os.path.join(profile, "episodes.csv"),
        }
    output = os.path.join(args.output_dir, "robustness_summary.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps({"output": os.path.abspath(output)}, indent=2))


if __name__ == "__main__":
    main()
