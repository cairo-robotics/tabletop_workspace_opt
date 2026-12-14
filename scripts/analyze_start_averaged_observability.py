#!/usr/bin/env python3
"""Compare nominal and start-pose-averaged observability predictors.

This analysis does not change the original geometry_observability function.
For every layout, it evaluates that function at the five start offsets already
used by the learned-decoder dataset and averages the resulting J_obs values.
Correlations are computed only over held-out random layouts.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from analyze_learned_decoder_geometry_transfer import (  # noqa: E402
    NAMED_LAYOUTS,
    bootstrap_spearman,
    load_layouts,
    spearman,
)
from run_cross_optimization_transfer_matrix import geometry_observability  # noqa: E402


METRICS = (
    "intent_correct_at_commit",
    "final_top_intent_correct",
    "first_correct_confident_sec_capped",
)


def geometry_observability_at_start(layout, start_xy):
    """Call the unchanged J_obs implementation at one specified start pose."""
    shifted = copy.deepcopy(layout)
    shifted["start_pose"][0] = float(start_xy[0])
    shifted["start_pose"][1] = float(start_xy[1])
    return geometry_observability(shifted)


def start_averaged_observability(layout, start_offsets_m):
    """Average J_obs over offsets relative to the layout's nominal start."""
    nominal = np.asarray(layout["start_pose"][:2], dtype=float)
    per_start = []
    for index, offset in enumerate(start_offsets_m):
        offset = np.asarray(offset, dtype=float)
        start = nominal + offset
        geometry = geometry_observability_at_start(layout, start)
        per_start.append({
            "start_index": int(index),
            "offset_x_m": float(offset[0]),
            "offset_y_m": float(offset[1]),
            "start_x_m": float(start[0]),
            "start_y_m": float(start[1]),
            "J_obs_mean_nearest_angle_deg": float(
                geometry["mean_target_nearest_angle_deg"]),
            "minimum_pairwise_start_angle_deg": float(
                geometry["minimum_pairwise_start_angle_deg"]),
        })
    return {
        "mean_J_obs_deg": float(np.mean([
            row["J_obs_mean_nearest_angle_deg"] for row in per_start])),
        "std_J_obs_across_starts_deg": float(np.std([
            row["J_obs_mean_nearest_angle_deg"] for row in per_start], ddof=0)),
        "minimum_J_obs_across_starts_deg": float(np.min([
            row["J_obs_mean_nearest_angle_deg"] for row in per_start])),
        "maximum_J_obs_across_starts_deg": float(np.max([
            row["J_obs_mean_nearest_angle_deg"] for row in per_start])),
        "per_start": per_start,
    }


def paired_bootstrap_rho_difference(x_nominal, x_average, y, rng, samples):
    """Layout-bootstrap CI for rho(average,y) - rho(nominal,y)."""
    x_nominal = np.asarray(x_nominal, dtype=float)
    x_average = np.asarray(x_average, dtype=float)
    y = np.asarray(y, dtype=float)
    estimates = []
    for _ in range(samples):
        indices = rng.integers(0, len(y), size=len(y))
        nominal_rho = spearman(x_nominal[indices], y[indices])
        average_rho = spearman(x_average[indices], y[indices])
        if nominal_rho is None or average_rho is None:
            continue
        difference = average_rho - nominal_rho
        if np.isfinite(difference):
            estimates.append(float(difference))
    if not estimates:
        raise RuntimeError("no valid paired bootstrap samples")
    return {
        "rho_difference_average_minus_nominal": float(
            spearman(x_average, y) - spearman(x_nominal, y)),
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
        "valid_bootstrap_samples": int(len(estimates)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026110603)
    args = parser.parse_args()

    evaluation_path = Path(args.evaluation).expanduser().resolve()
    manifest_path = Path(args.dataset_manifest).expanduser().resolve()
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layouts, sources = load_layouts(manifest)

    offsets = manifest["start_offsets_m"]
    if len(offsets) < 2:
        raise RuntimeError("multiple start offsets are required")
    nominal_indices = [
        index for index, value in enumerate(offsets)
        if np.allclose(value, [0.0, 0.0], atol=1.0e-12)
    ]
    if len(nominal_indices) != 1:
        raise RuntimeError("exactly one nominal [0,0] start offset is required")

    heldout_ids = list(evaluation["evaluation_contract"]["heldout_layout_ids"])
    if set(heldout_ids) & set(NAMED_LAYOUTS):
        raise RuntimeError("named layout leaked into held-out random layouts")

    rows = []
    per_start_rows = []
    for layout_id in heldout_ids + list(NAMED_LAYOUTS):
        layout = layouts[layout_id]
        nominal = geometry_observability(layout)
        averaged = start_averaged_observability(layout, offsets)
        performance = (
            evaluation["heldout_random"]["by_layout"][layout_id]
            if layout_id in heldout_ids
            else evaluation["named_evaluation"][layout_id]
        )
        row = {
            "layout_id": layout_id,
            "layout_group": "heldout_random" if layout_id in heldout_ids else "named",
            "source_path": sources[layout_id]["path"],
            "nominal_J_obs_deg": float(nominal["mean_target_nearest_angle_deg"]),
            "mean_J_obs_deg": averaged["mean_J_obs_deg"],
            "std_J_obs_across_starts_deg": averaged["std_J_obs_across_starts_deg"],
            "minimum_J_obs_across_starts_deg": averaged["minimum_J_obs_across_starts_deg"],
            "maximum_J_obs_across_starts_deg": averaged["maximum_J_obs_across_starts_deg"],
        }
        for metric in METRICS:
            row[metric] = float(performance[metric]["mean"])
        rows.append(row)
        for start_row in averaged["per_start"]:
            per_start_rows.append({
                "layout_id": layout_id,
                "layout_group": row["layout_group"],
                **start_row,
            })

    heldout_rows = [row for row in rows if row["layout_group"] == "heldout_random"]
    nominal_values = np.asarray([row["nominal_J_obs_deg"] for row in heldout_rows])
    average_values = np.asarray([row["mean_J_obs_deg"] for row in heldout_rows])
    rng = np.random.default_rng(args.bootstrap_seed)
    comparisons = {}
    for metric in METRICS:
        outcomes = np.asarray([row[metric] for row in heldout_rows])
        comparisons[metric] = {
            "nominal_start_J_obs": bootstrap_spearman(
                nominal_values, outcomes, rng, args.bootstrap_samples),
            "start_averaged_J_obs": bootstrap_spearman(
                average_values, outcomes, rng, args.bootstrap_samples),
            "paired_rho_difference": paired_bootstrap_rho_difference(
                nominal_values, average_values, outcomes, rng, args.bootstrap_samples),
        }

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "hypothesis": (
            "A geometry-to-learned-decoder relationship persists when observability "
            "is averaged over the same five start offsets used in evaluation."),
        "definition": (
            "mean_J_obs(L) = mean over sampled starts s_k of J_obs(L, s_k)"),
        "original_J_obs_implementation_modified": False,
        "start_offsets_m": offsets,
        "start_count": len(offsets),
        "decoder_performance_aggregation": (
            "Each layout metric is already aggregated over the same five requested "
            "start offsets, seven targets, and six repetitions per target/start."),
        "correlation_population": "15 held-out random layouts only",
        "bootstrap_unit": "layout",
        "bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "predictor_comparison": comparisons,
        "layout_rows": rows,
    }
    (output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    with (output_dir / "layout_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "per_start_geometry.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_start_rows[0]))
        writer.writeheader()
        writer.writerows(per_start_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.3), constrained_layout=True)
    panels = (
        (axes[0, 0], "nominal_J_obs_deg", "intent_correct_at_commit", "Nominal J_obs", 100.0),
        (axes[0, 1], "mean_J_obs_deg", "intent_correct_at_commit", "Start-averaged J_bar_obs", 100.0),
        (axes[1, 0], "nominal_J_obs_deg", "first_correct_confident_sec_capped", "Nominal J_obs", 1.0),
        (axes[1, 1], "mean_J_obs_deg", "first_correct_confident_sec_capped", "Start-averaged J_bar_obs", 1.0),
    )
    for axis, predictor, metric, predictor_label, scale in panels:
        axis.scatter(
            [row[predictor] for row in heldout_rows],
            [scale * row[metric] for row in heldout_rows],
            color="#607d8b", alpha=0.82)
        key = "nominal_start_J_obs" if predictor == "nominal_J_obs_deg" else "start_averaged_J_obs"
        cell = comparisons[metric][key]
        axis.set_title("{}: rho={:.3f} [{:.3f}, {:.3f}]".format(
            predictor_label, cell["spearman_rho"], cell["ci95_low"], cell["ci95_high"]))
        axis.set_xlabel("Observability (degrees)")
        axis.set_ylabel(
            "Commit accuracy (%)" if metric == "intent_correct_at_commit"
            else "First correct confidence (s, 30 s capped)")
        axis.grid(alpha=0.25)
    fig.suptitle(
        "Nominal versus five-start-averaged observability\n"
        "Frozen learned decoder on 15 held-out random layouts",
        fontweight="bold")
    fig.savefig(output_dir / "start_averaged_observability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    labels = {
        "intent_correct_at_commit": "Commit intent accuracy",
        "final_top_intent_correct": "Final-top intent accuracy",
        "first_correct_confident_sec_capped": "First-correct-confidence time (30 s capped)",
    }
    lines = [
        "# Start-pose-averaged observability analysis", "",
        "## Hypothesis", "", report["hypothesis"], "",
        "## Method", "",
        "The original `geometry_observability` implementation was left unchanged. For each",
        "layout, it was evaluated at the five dataset start offsets (nominal and +/-2 cm",
        "along x or y), then averaged to form `J_bar_obs`. Learned-decoder outcomes were",
        "already aggregated over the same starts. Correlations use only the 15 held-out",
        "random layouts; confidence intervals use 10,000 layout-level bootstrap samples.", "",
        "## Result", "",
        "| Learned-decoder outcome | Nominal J_obs rho [95% CI] | J_bar_obs rho [95% CI] | Delta rho (average - nominal) [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        item = comparisons[metric]
        nominal = item["nominal_start_J_obs"]
        average = item["start_averaged_J_obs"]
        delta = item["paired_rho_difference"]
        lines.append(
            "| {} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] |".format(
                labels[metric],
                nominal["spearman_rho"], nominal["ci95_low"], nominal["ci95_high"],
                average["spearman_rho"], average["ci95_low"], average["ci95_high"],
                delta["rho_difference_average_minus_nominal"],
                delta["ci95_low"], delta["ci95_high"]))
    lines.extend([
        "", "![Nominal and start-averaged observability](start_averaged_observability.png)", "",
        "## Quick conclusion", "",
        "The start-averaged analysis tests whether the geometry-transfer result survives",
        "small changes to the user's initial end-effector pose. A similar correlation sign",
        "and magnitude for `J_bar_obs` indicates that the learned-decoder relationship is",
        "not an artifact of evaluating geometry at only the nominal start pose.", "",
    ])
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "analysis": str((output_dir / "analysis.json").resolve()),
        "summary": str((output_dir / "summary.md").resolve()),
        "figure": str((output_dir / "start_averaged_observability.png").resolve()),
        "heldout_layouts": len(heldout_rows),
        "predictor_comparison": comparisons,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
