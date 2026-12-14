#!/usr/bin/env python3
"""Render a matched MuJoCo teaser for baseline and optimized workspaces."""

import argparse
import json
import os
from pathlib import Path

# Must be set before importing mujoco on headless machines.
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "src" / "assets" / "scene_sandwich_training.xml"
DEFAULT_BASELINE = ROOT / "results" / "sandwich_layout_naive_lineup_score.json"
DEFAULT_OPTIMIZED = ROOT / "results" / "sandwich_layout_local_angle_repair_seed6231.json"
DEFAULT_OUTPUT = ROOT / "results" / "paper_figures"

OBJECT_NAMES = (
    "bread_bottom",
    "beef_patty",
    "tomato",
    "onion",
    "cheese",
    "bread_top",
    "lettuce",
)


def load_layout(path: Path, key: str):
    payload = json.loads(path.read_text())
    ids = payload.get("candidate_ids", [str(i) for i in range(30, 37)])
    positions = payload[key]
    return np.asarray([positions[candidate_id]["xy"] for candidate_id in ids], dtype=float)


def set_layout(model, data, layout_xy):
    if layout_xy.shape != (len(OBJECT_NAMES), 2):
        raise ValueError(f"Expected a 7x2 layout, got {layout_xy.shape}")
    for body_name, xy in zip(OBJECT_NAMES, layout_xy):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Scene does not contain object body '{body_name}'")
        mocap_id = model.body_mocapid[body_id]
        if mocap_id < 0:
            raise ValueError(f"Object body '{body_name}' is not a mocap body")
        data.mocap_pos[mocap_id, :2] = xy
    mujoco.mj_forward(model, data)


def add_intent_rays(renderer, start_xy, layout_xy):
    """Add faint scene-space rays without changing the physical model."""
    scene = renderer.scene
    z = 0.958
    colors = np.asarray(
        [
            [0.10, 0.55, 0.82, 0.27],
            [0.93, 0.45, 0.12, 0.27],
            [0.18, 0.68, 0.38, 0.27],
            [0.83, 0.20, 0.23, 0.27],
            [0.52, 0.35, 0.75, 0.27],
            [0.55, 0.38, 0.31, 0.27],
            [0.89, 0.42, 0.67, 0.27],
        ],
        dtype=np.float32,
    )
    for xy, rgba in zip(layout_xy, colors):
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).reshape(-1),
            rgba,
        )
        mujoco.mjv_makeConnector(
            geom,
            mujoco.mjtGeom.mjGEOM_LINE,
            2.0,
            float(start_xy[0]),
            float(start_xy[1]),
            z,
            float(xy[0]),
            float(xy[1]),
            z,
        )
        scene.ngeom += 1


def render_panel(model, layout_xy, width, height, rays=False):
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        mujoco.mj_resetData(model, data)
    set_layout(model, data, layout_xy)

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.55, 0.0, 0.92]
    camera.distance = 1.48
    camera.azimuth = 90.0
    camera.elevation = -60.0

    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=camera)
    if rays:
        add_intent_rays(renderer, np.asarray([0.4, -0.3]), layout_xy)
    image = Image.fromarray(renderer.render())
    renderer.close()
    return image


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def compose(left, right, labels=None, rays=False):
    gap = 12
    header = 82
    footer = 0
    canvas = Image.new(
        "RGB", (left.width + right.width + gap, header + left.height + footer), "white"
    )
    canvas.paste(left, (0, header))
    canvas.paste(right, (left.width + gap, header))
    draw = ImageDraw.Draw(canvas)
    title_font = font(34, bold=True)

    if labels is None:
        labels = ("(a) Lower intent observability", "(b) Higher intent observability")
    centers = (left.width // 2, left.width + gap + right.width // 2)
    for label, center in zip(labels, centers):
        box = draw.textbbox((0, 0), label, font=title_font)
        draw.text((center - (box[2] - box[0]) / 2, 22), label, fill="#17212b", font=title_font)

    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--baseline-key", default="initial_positions")
    parser.add_argument("--optimized", type=Path, default=DEFAULT_OPTIMIZED)
    parser.add_argument("--optimized-key", default="optimized_positions")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-prefix", default="mujoco_workspace_teaser")
    parser.add_argument("--left-label", default="(a) Lower intent observability")
    parser.add_argument("--right-label", default="(b) Higher intent observability")
    parser.add_argument("--panel-width", type=int, default=1200)
    parser.add_argument("--panel-height", type=int, default=760)
    args = parser.parse_args()

    baseline_xy = load_layout(args.baseline, args.baseline_key)
    optimized_xy = load_layout(args.optimized, args.optimized_key)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for suffix, rays in (("clean", False), ("intent_rays", True)):
        left = render_panel(model, baseline_xy, args.panel_width, args.panel_height, rays=rays)
        right = render_panel(model, optimized_xy, args.panel_width, args.panel_height, rays=rays)
        teaser = compose(
            left,
            right,
            labels=(args.left_label, args.right_label),
            rays=rays,
        )
        png = args.output_dir / f"{args.output_prefix}_{suffix}.png"
        pdf = args.output_dir / f"{args.output_prefix}_{suffix}.pdf"
        teaser.save(png, dpi=(300, 300))
        teaser.save(pdf, "PDF", resolution=300.0)
        print(png)
        print(pdf)


if __name__ == "__main__":
    main()
