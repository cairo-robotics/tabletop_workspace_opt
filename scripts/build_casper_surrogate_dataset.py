#!/usr/bin/env python3
"""Join CASPER layout features with physical trial outcomes.

The output is a calibration dataset, not a fitted model. Each row represents
one target trial and contains the target-specific early-evidence geometry,
layout aggregates, measured latency, and intent-inference outcomes.
"""

import argparse
import csv
import json
import os
import sys


def _number(value, integer=False):
    if value is None or str(value).strip() == "":
        return None
    return int(float(value)) if integer else float(value)


def _boolean(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


def _flatten(prefix, values, output):
    for key, value in values.items():
        if isinstance(value, (dict, list)):
            continue
        output[prefix + key] = value


def _outcome(row):
    first_correct = _number(row.get("first_correct_confident_sec"))
    wrong_count = _number(row.get("wrong_confident_count"), integer=True) or 0
    if first_correct is None:
        return "no_correct_confident_prediction"
    if wrong_count > 0:
        return "wrong_confident_before_correct"
    return "correct_without_wrong_confident"


def build_rows(runs, step_id):
    output = []
    run_summaries = []
    for feature_path, trial_path in runs:
        with open(os.path.expanduser(feature_path), "r", encoding="utf-8") as handle:
            features = json.load(handle)
        by_id = {
            str(item["candidate_id"]): item for item in features.get("per_goal", [])
        }
        run_rows = 0
        unmatched = []
        with open(os.path.expanduser(trial_path), "r", encoding="utf-8", newline="") as handle:
            for trial in csv.DictReader(handle):
                if step_id and trial.get("step_id") != step_id:
                    continue
                target_id = str(trial.get("target_candidate_id") or "")
                target_features = by_id.get(target_id)
                if target_features is None:
                    unmatched.append(target_id)
                    continue
                row = {
                    "condition_id": trial.get("condition_id") or features.get("condition_id") or "",
                    "trial_id": trial.get("trial_id") or "",
                    "target_candidate_id": target_id,
                    "target_object_name": target_features.get("object_name") or "",
                    "outcome_class": _outcome(trial),
                    "label_final_intent_match": _boolean(trial.get("final_intent_match")),
                    "label_first_commit_correct": _boolean(trial.get("first_commit_correct")),
                    "label_wrong_confident_count": _number(
                        trial.get("wrong_confident_count"), integer=True
                    ),
                    "label_false_confident_rate": _number(trial.get("false_confident_rate")),
                    "label_first_correct_confident_sec": _number(
                        trial.get("first_correct_confident_sec")
                    ),
                    "label_first_correct_commit_sec": _number(
                        trial.get("first_correct_commit_sec")
                    ),
                    "measured_duration_sec": _number(trial.get("duration_sec")),
                    "measured_mean_observation_age_sec": _number(
                        trial.get("mean_observation_age_sec")
                    ),
                    "measured_p95_observation_age_sec": _number(
                        trial.get("p95_observation_age_sec")
                    ),
                    "measured_mean_pose_drift_m": _number(trial.get("mean_pose_drift_m")),
                    "source_feature_json": os.path.abspath(os.path.expanduser(feature_path)),
                    "source_trial_csv": os.path.abspath(os.path.expanduser(trial_path)),
                }
                _flatten("goal_", target_features, row)
                _flatten("layout_", features.get("aggregate", {}), row)
                output.append(row)
                run_rows += 1
        run_summaries.append(
            {
                "feature_json": os.path.abspath(os.path.expanduser(feature_path)),
                "trial_csv": os.path.abspath(os.path.expanduser(trial_path)),
                "rows": run_rows,
                "unmatched_target_ids": sorted(set(unmatched)),
            }
        )
    return output, run_summaries


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        metavar=("FEATURE_JSON", "TRIAL_CSV"),
        required=True,
    )
    parser.add_argument("--step-id", default="select_sandwich_item")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--metadata-output", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    rows, runs = build_rows(args.run, args.step_id)
    if not rows:
        raise RuntimeError("no matched CASPER trial rows")
    _write_csv(os.path.expanduser(args.output_csv), rows)
    metadata = {
        "version": "casper_surrogate_calibration_dataset_v1",
        "rows": len(rows),
        "runs": runs,
        "step_id": args.step_id,
        "warning": "Calibration dataset only; do not fit a surrogate from too few independent layouts.",
    }
    if args.metadata_output:
        path = os.path.abspath(os.path.expanduser(args.metadata_output))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
