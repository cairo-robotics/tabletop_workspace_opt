#!/usr/bin/env python3
"""Select and visualize representative descriptor-disagreement breakfast layouts."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_headless_sa_layouts import make_config
from shared_autonomy.headless_virtual_user_sim import simulate_episode


RESULTS = ROOT / "results" / "breakfast_descriptor_transfer_v1"
OUTPUT = ROOT / "results" / "cross_task_descriptor_summary_v1"
PHASE1_START = np.asarray([0.452, 0.160])
OFFSETS = tuple(np.asarray(x) for x in ((0, 0), (.02, 0), (-.02, 0), (0, .02), (0, -.02)))
HALF = {"cereal": (.086, .023), "milk": (.050, .030)}
COLORS = ("#4477AA", "#EE7733", "#228833")


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def command_sep(goals, start, steps=12, step_m=.005):
    values = []
    for true in range(3):
        state = start.copy(); trajectory = []
        for _ in range(steps):
            trajectory.append(state.copy())
            delta = goals[true] - state
            state += unit(delta) * min(step_m, np.linalg.norm(delta))
        for alt in range(3):
            if alt != true:
                values.append(np.mean([
                    np.sum((unit(goals[true] - point) - unit(goals[alt] - point)) ** 2)
                    for point in trajectory]))
    return float(min(values))


def select_cases(frame):
    data = frame.copy()
    for column in ("J_obs", "J_task", "J_sep"):
        data[column + "_pct"] = data[column].rank(pct=True)
    data["fcc_mean"] = (data.bayesian_fcc + data.pomdp_fcc) / 2
    data["fcc_bad_pct"] = data.fcc_mean.rank(pct=True)
    obs_task = data.loc[(data.J_obs_pct - data.J_task_pct).idxmax()]
    both = data.loc[data[["J_obs_pct", "J_task_pct"]].min(axis=1).idxmax()]
    # Require genuinely high observer-aware score, then select the worst FCC
    # within that predeclared top-quintile subset.
    high_sep = data[data.J_sep_pct >= .80]
    sep_bad = high_sep.loc[high_sep.fcc_bad_pct.idxmax()]
    return (("High Jₒᵦₛ / low Jₜₐₛₖ", obs_task),
            ("Both high", both),
            ("High Jₛₑₚ / poor FCC", sep_bad))


def phase_context(layout, group):
    if group == "ingredient":
        return PHASE1_START, [PHASE1_START + offset for offset in OFFSETS], 0
    ingredients = [item for item in layout["objects"] if item["group"] == "ingredient"]
    goals = np.asarray([item["pregrasp_pose"][:2] for item in layout["objects"]
                        if item["group"] == "milk"])
    candidates = []
    for index, item in enumerate(ingredients):
        base = np.asarray(item["pregrasp_pose"][:2]) + np.asarray([-.04, 0])
        starts = [base + offset for offset in OFFSETS]
        candidates.append((min(command_sep(goals, start) for start in starts), index, base, starts))
    _, index, base, starts = min(candidates)
    return base, starts, index * len(OFFSETS)


def trajectory(layout, group, start, target, start_index):
    active = [item for item in layout["objects"] if item["group"] == group]
    episode_layout = {"layout_id": layout["layout_id"] + ":" + group,
                      "start_pose": [float(start[0]), float(start[1]), .42], "objects": active}
    phase_index = 0 if group == "ingredient" else 1
    seed = 20261118 * 100 + phase_index * 1_000_000 + start_index * 10_000 + target * 100
    outcome = simulate_episode(episode_layout, target, "bayesian", seed, make_config("realistic"))
    return np.asarray([entry["state_xy"] for entry in outcome["log"]
                       if entry["phase"] in ("intent_control", "pregrasp_align")])


def draw_panel(ax, layout, group, row, heading=None):
    active = [item for item in layout["objects"] if item["group"] == group]
    base, starts, start_index = phase_context(layout, group)
    for item in layout["objects"]:
        hx, hy = HALF[item["template"]]
        center = np.asarray(item["pose"][:2])
        is_active = item["group"] == group
        patch = Rectangle(center - [hx, hy], 2 * hx, 2 * hy,
                          facecolor="#dddddd" if not is_active else "white",
                          edgecolor="#aaaaaa" if not is_active else "#444444",
                          linewidth=.7, alpha=.75, zorder=1)
        ax.add_patch(patch)
    for target, item in enumerate(active):
        goal = np.asarray(item["pregrasp_pose"][:2])
        ax.plot([base[0], goal[0]], [base[1], goal[1]], "--", color=COLORS[target],
                alpha=.35, linewidth=.9, zorder=2)
        path = trajectory(layout, group, base, target, start_index)
        ax.plot(path[:, 0], path[:, 1], color=COLORS[target], linewidth=1.8, zorder=4)
        ax.scatter(*goal, marker="*", s=65, color=COLORS[target], edgecolor="white",
                   linewidth=.5, zorder=6)
        ax.text(goal[0], goal[1] + .025, item["name"].replace("_", " "), fontsize=6.5,
                ha="center", color=COLORS[target])
    starts = np.asarray(starts)
    ax.scatter(starts[:, 0], starts[:, 1], marker="x", s=22, color="black", linewidth=.8, zorder=7)
    ax.scatter(*base, marker="D", s=22, color="black", zorder=8)
    if heading:
        ax.set_title(heading, fontsize=9.0, weight="bold", pad=7)
    if row == 0:
        ax.text(.02, .03, "Ingredient phase", transform=ax.transAxes, fontsize=7.5,
                bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
    else:
        ax.text(.02, .03, "Milk phase (hardest predecessor)", transform=ax.transAxes, fontsize=7.5,
                bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
    ax.set_xlim(.25, .88); ax.set_ylim(-.48, .48); ax.set_aspect("equal")
    ax.grid(alpha=.15); ax.tick_params(labelsize=7)


def main():
    frame = pd.read_csv(RESULTS / "layout_results.csv")
    frame = frame[frame.layout_id.str.startswith("breakfast_random")].copy()
    cases = select_cases(frame)
    fig, axes = plt.subplots(2, 3, figsize=(11.1, 6.35), sharex=True, sharey=True)
    records = []
    for column, (label, row) in enumerate(cases):
        layout = json.loads((RESULTS / "layouts" / f"{row.layout_id}.json").read_text())
        heading = f"{label}\n{row.layout_id.replace('breakfast_', '')}"
        draw_panel(axes[0, column], layout, "ingredient", 0, heading)
        axes[0, column].text(
            .98, .97,
            f"Jₒᵦₛ {row.J_obs:.1f}  |  Jₜₐₛₖ {row.J_task:.3f}  |  Jₛₑₚ {row.J_sep:.1f}\n"
            f"FCC: MAP {row.bayesian_fcc:.2f}s  |  QMDP {row.pomdp_fcc:.2f}s",
            transform=axes[0, column].transAxes, ha="right", va="top", fontsize=6.8,
            bbox={"facecolor": "white", "alpha": .84, "edgecolor": "#cccccc", "pad": 2})
        draw_panel(axes[1, column], layout, "milk", 1)
        records.append({"case": label, "layout_id": row.layout_id,
                        "J_obs": row.J_obs, "J_task": row.J_task, "J_sep": row.J_sep,
                        "MAP_FCC": row.bayesian_fcc, "QMDP_FCC": row.pomdp_fcc})
    axes[0, 0].set_ylabel("y (m)"); axes[1, 0].set_ylabel("y (m)")
    for ax in axes[1]: ax.set_xlabel("x (m)")
    fig.suptitle("Why the geometry descriptors disagree", fontsize=12, weight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .96))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "descriptor_disagreement_cases.png", dpi=300)
    fig.savefig(OUTPUT / "descriptor_disagreement_cases.pdf")
    pd.DataFrame(records).to_csv(OUTPUT / "descriptor_disagreement_cases.csv", index=False)
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
