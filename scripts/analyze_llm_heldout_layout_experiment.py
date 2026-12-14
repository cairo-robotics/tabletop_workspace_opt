#!/usr/bin/env python3
"""Create paired statistics and a compact figure for the LLM layout experiment."""

import argparse
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = {
    "grasp_success": ("Grasp success", 100.0, "percentage points"),
    "intent_correct": ("Correct commit", 100.0, "percentage points"),
    "completion_time_sec": ("Completion time", 1.0, "seconds"),
    "llm_decision_count": ("LLM decisions", 1.0, "decisions"),
    "wrong_object_collision": ("Wrong-object collision", 100.0, "percentage points"),
    "qmdp_intervention_fraction": ("QMDP intervention", 100.0, "percentage points"),
    "mean_control_conflict_deg": ("Mean control conflict", 1.0, "degrees"),
}


def value(row, metric):
    if metric == "llm_decision_count":
        return float(row[metric])
    return float(row["result"][metric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.path.join(
        PROJECT_ROOT, "results", "headless_sa", "llm_heldout_layout_experiment_v1", "summary.json"))
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026102191)
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = [r for r in payload["episodes"] if r["status"] == "ok"]
    keyed = {(r["pair_id"], r["target_id"], r["repetition"], r["condition"]): r for r in rows}
    layouts = sorted({r["pair_id"] for r in rows})
    pairs = []
    for layout in layouts:
        for target in sorted({r["target_id"] for r in rows if r["pair_id"] == layout}):
            for repetition in sorted({r["repetition"] for r in rows if r["pair_id"] == layout and r["target_id"] == target}):
                opt = keyed[(layout, target, repetition, "optimized")]
                rnd = keyed[(layout, target, repetition, "random")]
                pairs.append((layout, opt, rnd))

    rng = np.random.default_rng(args.seed)
    stats = {}
    per_layout = {}
    for metric, (label, scale, unit) in METRICS.items():
        layout_diffs = np.asarray([
            np.mean([value(o, metric) - value(r, metric) for layout, o, r in pairs if layout == lid])
            for lid in layouts
        ])
        boot = np.empty(args.bootstrap_samples)
        for idx in range(args.bootstrap_samples):
            boot[idx] = np.mean(rng.choice(layout_diffs, size=len(layouts), replace=True))
        opt_values = np.asarray([value(o, metric) for _, o, _ in pairs])
        rnd_values = np.asarray([value(r, metric) for _, _, r in pairs])
        stats[metric] = {
            "label": label, "unit": unit, "optimized_mean": float(np.mean(opt_values)),
            "random_mean": float(np.mean(rnd_values)),
            "paired_difference_optimized_minus_random": float(np.mean(opt_values - rnd_values)),
            "cluster_bootstrap_ci95_low": float(np.percentile(boot, 2.5)),
            "cluster_bootstrap_ci95_high": float(np.percentile(boot, 97.5)),
            "cluster_unit": "held-out random layout", "clusters": len(layouts),
            "paired_episodes": len(pairs), "bootstrap_samples": args.bootstrap_samples,
        }
        per_layout[metric] = {lid: float(diff) for lid, diff in zip(layouts, layout_diffs)}

    report = {
        "design": payload["design"], "model": payload["model"],
        "completed_episodes": payload["completed_episodes"], "failed_episodes": payload["failed_episodes"],
        "paired_episode_count": len(pairs), "heldout_layout_count": len(layouts),
        "statistics": stats, "per_layout_paired_differences": per_layout,
    }
    output_dir = os.path.dirname(os.path.abspath(args.input))
    report_path = os.path.join(output_dir, "paired_analysis.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    success = stats["grasp_success"]
    axes[0].bar([0, 1], [100 * success["random_mean"], 100 * success["optimized_mean"]],
                color=["#8A94A6", "#1976D2"], width=0.62)
    axes[0].set_xticks([0, 1], ["Random layouts", "Optimized layout"])
    axes[0].set_ylabel("Grasp success (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Overall outcome", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    for i, val in enumerate([100 * success["random_mean"], 100 * success["optimized_mean"]]):
        axes[0].text(i, val + 2, "{:.1f}%".format(val), ha="center", fontweight="bold")

    diffs = 100 * np.asarray([per_layout["grasp_success"][lid] for lid in layouts])
    x = np.arange(len(layouts))
    colors = ["#1976D2" if d >= 0 else "#D95F02" for d in diffs]
    axes[1].bar(x, diffs, color=colors)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(100 * success["paired_difference_optimized_minus_random"], color="#1976D2",
                    linestyle="--", linewidth=1.5, label="Mean: +{:.1f} pp".format(
                        100 * success["paired_difference_optimized_minus_random"]))
    axes[1].set_xticks(x, [str(i + 1) for i in x])
    axes[1].set_xlabel("Held-out random layout")
    axes[1].set_ylabel("Optimized − random success (pp)")
    axes[1].set_title("Paired effect by layout", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    lo = 100 * success["cluster_bootstrap_ci95_low"]
    hi = 100 * success["cluster_bootstrap_ci95_high"]
    policy_label = "POMDP + QMDP" if payload.get("policy") == "pomdp" else "Bayesian shared autonomy"
    fig.suptitle("LLM joystick user · {}\n"
                 "{} paired episodes across {} held-out layouts · cluster-bootstrap 95% CI: [{:.1f}, {:.1f}] pp".format(
                     policy_label, len(pairs), len(layouts), lo, hi),
                 fontsize=12.5, fontweight="bold")
    figure_path = os.path.join(output_dir, "llm_heldout_layout_summary.png")
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    print(json.dumps({"report": report_path, "figure": figure_path, "statistics": stats}, indent=2))


if __name__ == "__main__":
    main()
