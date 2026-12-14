#!/usr/bin/env python3
"""Render a three-stage breakfast-task teaser for the main paper."""

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "breakfast_descriptor_transfer_v1"
OUTPUT = ROOT / "results" / "paper_figures"
SCENE = ROOT / "src" / "assets" / "scene_breakfast_3x3.xml"
LOW_ID = "breakfast_random_031"
HIGH_ID = "breakfast_random_044"
PHASE1_START = np.asarray([0.452, 0.160])
OFFSETS = tuple(np.asarray(x) for x in ((0, 0), (.02, 0), (-.02, 0), (0, .02), (0, -.02)))
COLORS = ("#0072B2", "#D55E00", "#009E73")


def unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def load_layout(layout_id):
    return json.loads((RESULTS / "layouts" / f"{layout_id}.json").read_text())


def set_layout(model, data, layout):
    for item in layout["objects"]:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item["name"])
        mocap_id = model.body_mocapid[body_id]
        data.mocap_pos[mocap_id, :2] = item["pose"][:2]
    mujoco.mj_forward(model, data)


def render_layout(model, layout, width=900, height=520):
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    set_layout(model, data, layout)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.56, 0.0, 0.98]
    camera.distance = 1.55
    camera.azimuth = 90.0
    camera.elevation = -66.0
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=camera)
    image = renderer.render().copy()
    renderer.close()
    return image


def phase_starts(layout, group):
    if group == "ingredient":
        return [PHASE1_START + offset for offset in OFFSETS]
    ingredients = [item for item in layout["objects"] if item["group"] == "ingredient"]
    return [
        np.asarray(item["pregrasp_pose"][:2]) + np.asarray([-.04, 0]) + offset
        for item in ingredients for offset in OFFSETS
    ]


def early_path(start, goal, steps=12, step_m=.005):
    state = np.asarray(start, dtype=float).copy()
    path = [state.copy()]
    for _ in range(steps):
        delta = goal - state
        state += unit(delta) * min(step_m, float(np.linalg.norm(delta)))
        path.append(state.copy())
    return np.asarray(path)


def local_sep(start, goals, true, steps=12):
    path = early_path(start, goals[true], steps=steps)[:-1]
    return min(
        np.mean([
            np.sum((unit(goals[true] - point) - unit(goals[alt] - point)) ** 2)
            for point in path
        ])
        for alt in range(3) if alt != true
    )


def select_contrast_context(low, high):
    candidates = []
    for group in ("ingredient", "milk"):
        low_goals = np.asarray([x["pregrasp_pose"][:2] for x in low["objects"] if x["group"] == group])
        high_goals = np.asarray([x["pregrasp_pose"][:2] for x in high["objects"] if x["group"] == group])
        low_starts = phase_starts(low, group)
        high_starts = phase_starts(high, group)
        for start_index in range(min(len(low_starts), len(high_starts))):
            for true in range(3):
                low_sep = local_sep(low_starts[start_index], low_goals, true)
                high_sep = local_sep(high_starts[start_index], high_goals, true)
                candidates.append((high_sep - low_sep, group, start_index, true))
    return max(candidates)[1:]


def draw_trajectory_panel(ax, layout, group, start_index, heading):
    active = [x for x in layout["objects"] if x["group"] == group]
    goals = np.asarray([x["pregrasp_pose"][:2] for x in active])
    start = phase_starts(layout, group)[start_index]
    all_points = [start]
    for idx, goal in enumerate(goals):
        path = early_path(start, goal)
        all_points.extend(path)
        ax.plot(path[:, 0], path[:, 1], color=COLORS[idx], linewidth=2.6,
                solid_capstyle="round", zorder=4)
        ax.plot([path[-1, 0], goal[0]], [path[-1, 1], goal[1]], color=COLORS[idx],
                linewidth=.9, linestyle=(0, (2, 2)), alpha=.55, zorder=2)
        ax.scatter(*goal, color=COLORS[idx], marker="*", s=55, edgecolor="white",
                   linewidth=.5, zorder=5)
        all_points.append(goal)
    ax.scatter(*start, color="black", marker="D", s=25, zorder=6)
    points = np.asarray(all_points)
    center = points.mean(axis=0)
    span = max(np.ptp(points[:, 0]), np.ptp(points[:, 1]), .25)
    ax.set_xlim(center[0] - .58 * span, center[0] + .58 * span)
    ax.set_ylim(center[1] - .58 * span, center[1] + .58 * span)
    ax.set_aspect("equal")
    ax.set_title(heading, fontsize=8.6, weight="bold", pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#B9B9B9"); spine.set_linewidth(.7)
    ax.text(.03, .04, f"{group.capitalize()} phase", transform=ax.transAxes,
            fontsize=6.8, color="#444444")


def rounded_box(ax, xy, width, height, text, fc, ec="#444444", fontsize=8.0):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.025,rounding_size=0.025",
                           facecolor=fc, edgecolor=ec, linewidth=.8)
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center",
            fontsize=fontsize, weight="bold")
    return patch


def draw_transfer_cue(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    rounded_box(ax, (.08, .65), .84, .16, r"High $J_{\mathrm{task}}$", "#E8F2F8", "#0072B2", 9.0)
    ys = (.46, .29, .12)
    labels = ("Boltzmann/MAP", "POMDP/QMDP", "Frozen GRU")
    fills = ("#FBE8DA", "#E4F0F8", "#E8F4EC")
    # One common source with three parallel branches (not a controller cascade).
    trunk_x = .12
    ax.plot([.5, trunk_x], [.64, .61], color="#666666", linewidth=.85)
    ax.plot([trunk_x, trunk_x], [.61, .172], color="#666666", linewidth=.85)
    for y, label, fill in zip(ys, labels, fills):
        rounded_box(ax, (.25, y), .66, .105, label, fill, fontsize=7.5)
        branch_y = y + .0525
        ax.add_patch(FancyArrowPatch((trunk_x, branch_y), (.245, branch_y), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=.8, color="#666666"))
    ax.text(.5, .91, "Transfer across\ndownstream mechanisms", ha="center", va="center",
            fontsize=9.2, weight="bold")
    ax.text(.5, .025, "Earlier reliable intent evidence", ha="center", va="center",
            fontsize=7.6, color="#333333")


def main():
    low, high = load_layout(LOW_ID), load_layout(HIGH_ID)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    low_image, high_image = render_layout(model, low), render_layout(model, high)
    group, start_index, _ = select_contrast_context(low, high)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(12.0, 4.0))
    outer = fig.add_gridspec(1, 3, width_ratios=(1.7, 1.35, .9), wspace=.12)
    image_grid = outer[0].subgridspec(2, 1, hspace=.08)
    traj_grid = outer[1].subgridspec(2, 1, hspace=.28)
    image_axes = [fig.add_subplot(image_grid[i, 0]) for i in range(2)]
    traj_axes = [fig.add_subplot(traj_grid[i, 0]) for i in range(2)]
    transfer_ax = fig.add_subplot(outer[2])

    for ax, image, label in zip(
        image_axes,
        (low_image, high_image),
        ("(a) Low task-conditioned separability", "(b) High task-conditioned separability"),
    ):
        ax.imshow(image)
        ax.set_title(label, fontsize=9.2, weight="bold", pad=3)
        ax.axis("off")

    draw_trajectory_panel(traj_axes[0], low, group, start_index, "Similar early control directions")
    draw_trajectory_panel(traj_axes[1], high, group, start_index, "Earlier trajectory divergence")
    draw_transfer_cue(transfer_ax)

    fig.text(.205, .015, "Matched task constraints and similar static observability", ha="center",
             fontsize=8.0, color="#444444")
    fig.text(.555, .015, "Goal-conditioned early task trajectories", ha="center",
             fontsize=8.0, color="#444444")
    fig.subplots_adjust(left=.005, right=.995, top=.96, bottom=.07)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "breakfast_task_conditioned_teaser"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=400 if suffix == "png" else None,
                    bbox_inches="tight", pad_inches=.025)
    print(f"context: {group}, start_index={start_index}")
    print(stem)


if __name__ == "__main__":
    main()
