#!/usr/bin/env python3
"""Compare J_bar_obs, J_task, and J_sep on the same frozen-GRU layouts."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRU = ROOT / "results/learned_intent_decoder_v1/geometry_transfer/layout_metrics.csv"
DEFAULT_START = ROOT / "results/learned_intent_decoder_v1/start_pose_robustness/layout_metrics.csv"
DEFAULT_DESCRIPTORS = ROOT / "results/task_geometry_descriptor_transfer_v1/layout_descriptors.csv"
DEFAULT_OUTPUT = ROOT / "results/learned_intent_decoder_v1/descriptor_transfer_v2"

DESCRIPTORS = {
    "J_bar_obs": "mean_J_obs_deg",
    "J_task": "J_task_lower_cvar_command_sep",
    "J_sep": "J_sep_worst_slack",
}
METRICS = {
    "commit_accuracy": ("intent_correct_at_commit", 1.0),
    "FCC": ("first_correct_confident_sec_capped", -1.0),
    "wrong_confident_time": ("wrong_confident_time_sec", -1.0),
}
COLORS = {"J_bar_obs": "#4477AA", "J_task": "#228833", "J_sep": "#CC6677"}
MARKERS = {"J_bar_obs": "o", "J_task": "s", "J_sep": "^"}


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def rho(x, y):
    value = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).statistic
    return float(value)


def bootstrap_correlation(x, y, rng, samples):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    estimates = []
    while len(estimates) < samples:
        index = rng.integers(0, len(x), len(x))
        value = rho(x[index], y[index])
        if np.isfinite(value):
            estimates.append(value)
    low, high = np.percentile(estimates, (2.5, 97.5))
    return rho(x, y), float(low), float(high)


def bootstrap_difference(x_first, x_second, y, sign, rng, samples):
    x_first = np.asarray(x_first, dtype=float)
    x_second = np.asarray(x_second, dtype=float)
    y = np.asarray(y, dtype=float)
    estimates = []
    while len(estimates) < samples:
        index = rng.integers(0, len(y), len(y))
        value = sign * (rho(x_first[index], y[index]) - rho(x_second[index], y[index]))
        if np.isfinite(value):
            estimates.append(value)
    observed = sign * (rho(x_first, y) - rho(x_second, y))
    low, high = np.percentile(estimates, (2.5, 97.5))
    return float(observed), float(low), float(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gru-metrics", type=Path, default=DEFAULT_GRU)
    parser.add_argument("--start-metrics", type=Path, default=DEFAULT_START)
    parser.add_argument("--descriptors", type=Path, default=DEFAULT_DESCRIPTORS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026111901)
    args = parser.parse_args()

    gru = {row["layout_id"]: row for row in read_csv(args.gru_metrics)
           if row["layout_group"] == "heldout_random"}
    starts = {row["layout_id"]: row for row in read_csv(args.start_metrics)
              if row["layout_group"] == "heldout_random"}
    descriptors = {row["layout_id"]: row for row in read_csv(args.descriptors)}
    ids = sorted(set(gru) & set(starts) & set(descriptors))
    if len(ids) != 15:
        raise RuntimeError(f"expected 15 matched held-out layouts, found {len(ids)}")

    rows = []
    for layout_id in ids:
        rows.append({
            "layout_id": layout_id,
            "J_bar_obs": float(starts[layout_id]["mean_J_obs_deg"]),
            "J_task": float(descriptors[layout_id]["J_task_lower_cvar_command_sep"]),
            "J_sep": float(descriptors[layout_id]["J_sep_worst_slack"]),
            **{name: float(gru[layout_id][column])
               for name, (column, _) in METRICS.items()},
        })

    rng = np.random.default_rng(args.seed)
    correlations = []
    for metric, (_, sign) in METRICS.items():
        y = [row[metric] for row in rows]
        for descriptor in DESCRIPTORS:
            value, low, high = bootstrap_correlation(
                [row[descriptor] for row in rows], y, rng, args.bootstrap_samples)
            aligned = sign * value
            aligned_low, aligned_high = ((-high, -low) if sign < 0 else (low, high))
            correlations.append({
                "metric": metric, "descriptor": descriptor,
                "rho": value, "ci95_low": low, "ci95_high": high,
                "performance_aligned_rho": aligned,
                "aligned_ci95_low": aligned_low, "aligned_ci95_high": aligned_high,
                "n": len(rows),
            })

    differences = []
    for metric, (_, sign) in METRICS.items():
        y = [row[metric] for row in rows]
        for comparator in ("J_bar_obs", "J_sep"):
            value, low, high = bootstrap_difference(
                [row["J_task"] for row in rows],
                [row[comparator] for row in rows], y, sign, rng,
                args.bootstrap_samples)
            differences.append({
                "metric": metric, "contrast": f"J_task - {comparator}",
                "performance_aligned_delta_rho": value,
                "ci95_low": low, "ci95_high": high, "n": len(rows),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("layout_metrics.csv", rows),
                       ("descriptor_correlations.csv", correlations),
                       ("paired_correlation_differences.csv", differences)):
        with (args.output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)

    report = {
        "schema_version": 1,
        "analysis": "frozen learned-decoder transfer across three workspace descriptors",
        "model_retrained": False,
        "population": "15 held-out random sandwich layouts",
        "J_obs_variant": "five-start average over the same offsets used by decoder evaluation",
        "J_task_variant": "five-start lower-20%-CVaR trajectory command separation",
        "J_sep_variant": "prior nominal-start worst-case Gaussian confidence slack",
        "bootstrap_unit": "layout", "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed, "correlations": correlations,
        "paired_differences": differences,
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(report, indent=2))

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    x_base = np.arange(len(METRICS), dtype=float)
    offsets = {"J_bar_obs": -.16, "J_task": 0.0, "J_sep": .16}
    for descriptor in DESCRIPTORS:
        subset = [next(row for row in correlations
                       if row["metric"] == metric and row["descriptor"] == descriptor)
                  for metric in METRICS]
        x = x_base + offsets[descriptor]
        y = np.asarray([row["performance_aligned_rho"] for row in subset])
        low = np.asarray([row["aligned_ci95_low"] for row in subset])
        high = np.asarray([row["aligned_ci95_high"] for row in subset])
        ax.errorbar(x, y, yerr=np.vstack((y-low, high-y)), fmt=MARKERS[descriptor],
                    color=COLORS[descriptor], markersize=4, capsize=2,
                    linewidth=.9, label={"J_bar_obs": r"$\bar J_{obs}$",
                                         "J_task": r"$J_{task}$",
                                         "J_sep": r"$J_{sep}$"}[descriptor])
    ax.axhline(0, color="#777777", linewidth=.6)
    ax.set_xticks(x_base, ("Commit\naccuracy", "FCC", "Wrong-conf.\ntime"))
    ax.set_ylabel("Aligned Spearman $\\rho$")
    ax.set_ylim(-1.05, 1.05); ax.grid(axis="y", alpha=.2, linewidth=.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
    fig.tight_layout()
    fig.savefig(args.output_dir / "learned_decoder_descriptor_transfer.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "learned_decoder_descriptor_transfer.png",
                dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(json.dumps({"layouts": len(rows), "correlations": correlations,
                      "paired_differences": differences}, indent=2))


if __name__ == "__main__":
    main()
