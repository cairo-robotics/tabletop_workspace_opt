#!/usr/bin/env python3
"""Generate a primitive-object MuJoCo scene from a concise YAML manifest."""

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as element_tree

import yaml


ARM_HOME = [0.0, -1.1775, 0.0, 2.1761, 0.0, 0.5663, 3.3124]
SUPPORTED_SHAPES = {"box", "cylinder", "sphere", "ellipsoid"}


def _numbers(values, length, field):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError("{} must contain {} numbers".format(field, length))
    return [float(value) for value in values]


def _text(values):
    return " ".join("{:.8g}".format(float(value)) for value in values)


def _vertical_half_extent(shape, size):
    if shape == "sphere":
        return size[0]
    if shape == "cylinder":
        return size[1]
    return size[2]


def _validate_item(item, field):
    name = str(item.get("name") or "").strip()
    shape = str(item.get("shape") or "").strip().lower()
    if not name:
        raise ValueError("{}.name is required".format(field))
    if shape not in SUPPORTED_SHAPES:
        raise ValueError("{}.shape must be one of {}".format(field, sorted(SUPPORTED_SHAPES)))
    expected_size = 1 if shape == "sphere" else 2 if shape == "cylinder" else 3
    size = _numbers(item.get("size"), expected_size, "{}.size".format(field))
    xy = _numbers(item.get("xy"), 2, "{}.xy".format(field))
    rgba = _numbers(item.get("rgba", [0.7, 0.7, 0.7, 1.0]), 4, "{}.rgba".format(field))
    return name, shape, size, xy, rgba


def _append_item(worldbody, item, table_top_z, motion, index):
    name, shape, size, xy, rgba = _validate_item(item, "item[{}]".format(index))
    motion = str(motion).strip().lower()
    if motion not in ("dynamic", "kinematic", "static"):
        raise ValueError("item[{}].motion must be dynamic, kinematic, or static".format(index))
    half_height = _vertical_half_extent(shape, size)
    z = float(item.get("z", table_top_z + half_height + 0.001))
    yaw = float(item.get("yaw_rad", 0.0))
    quaternion = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    body = element_tree.SubElement(
        worldbody,
        "body",
        name=name,
        pos=_text([xy[0], xy[1], z]),
        quat=_text(quaternion),
        **({"mocap": "true"} if motion == "kinematic" else {})
    )
    if motion == "dynamic":
        element_tree.SubElement(body, "freejoint", name="{}_joint".format(name))
    attributes = {
        "name": "manip_object_{}".format(name)
        if motion != "static"
        else "landmark_{}".format(name),
        "type": shape,
        "size": _text(size),
        "rgba": _text(rgba),
        "contype": "1",
        "conaffinity": "1",
        "friction": "1.0 0.005 0.0001",
        "condim": "3",
    }
    if motion == "dynamic":
        attributes["mass"] = "{:.8g}".format(float(item.get("mass", 0.05)))
    element_tree.SubElement(body, "geom", **attributes)
    return {
        "name": name,
        "candidate_id": str(item.get("candidate_id", "")),
        "position": [xy[0], xy[1], z],
        "quaternion": quaternion,
        "half_height": half_height,
        "motion": motion,
    }


def _indent(element, level=0):
    spacing = "\n" + "  " * level
    child_spacing = "\n" + "  " * (level + 1)
    if len(element):
        if not element.text or not element.text.strip():
            element.text = child_spacing
        for child in element:
            _indent(child, level + 1)
        if not element[-1].tail or not element[-1].tail.strip():
            element[-1].tail = spacing
    if level and (not element.tail or not element.tail.strip()):
        element.tail = spacing


def load_scene_config(config_path):
    config_path = Path(config_path).expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text())
    scene = payload.get("scene", payload)
    configured = scene.get("output_xml")
    output_path = (
        (config_path.parents[2] / configured).resolve()
        if configured
        else config_path.with_suffix(".xml")
    )
    workspace = scene.get("training_workspace") or {}
    x_bounds = _numbers(workspace.get("x"), 2, "scene.training_workspace.x")
    y_bounds = _numbers(workspace.get("y"), 2, "scene.training_workspace.y")
    return {
        "path": config_path,
        "scene": scene,
        "output_xml": output_path,
        "object_names": tuple(str(item["name"]) for item in scene.get("objects") or []),
        "workspace_bounds": (tuple(x_bounds), tuple(y_bounds)),
        "min_object_separation_m": float(
            workspace.get("min_edge_clearance_m", 0.025)
        ),
    }


def generate(config_path, output_path=None):
    specification = load_scene_config(config_path)
    config_path = specification["path"]
    scene = specification["scene"]
    scene_name = str(scene.get("name") or config_path.stem)
    if output_path is None:
        output_path = specification["output_xml"]
    output_path = Path(output_path).expanduser().resolve()

    table = scene.get("table") or {}
    table_center = _numbers(table.get("center"), 3, "scene.table.center")
    table_half = _numbers(table.get("half_extents"), 3, "scene.table.half_extents")
    table_rgba = _numbers(table.get("rgba", [0.45, 0.30, 0.18, 1.0]), 4, "scene.table.rgba")
    table_top_z = table_center[2] + table_half[2]
    objects = list(scene.get("objects") or [])
    landmarks = list(scene.get("landmarks") or [])
    default_object_motion = str(scene.get("object_motion", "dynamic")).strip().lower()
    if default_object_motion not in ("dynamic", "kinematic"):
        raise ValueError("scene.object_motion must be dynamic or kinematic")
    if not objects:
        raise ValueError("scene.objects must not be empty")

    root = element_tree.Element("mujoco", model=scene_name)
    element_tree.SubElement(root, "compiler", angle="radian", coordinate="local")
    element_tree.SubElement(
        root, "option", timestep="0.002", gravity="0 0 -9.81", impratio="10"
    )
    defaults = element_tree.SubElement(root, "default")
    element_tree.SubElement(
        defaults,
        "geom",
        friction="1.0 0.005 0.0001",
        solref="0.02 1",
        solimp="0.90 0.95 0.001",
        condim="3",
    )
    element_tree.SubElement(root, "include", file="sawyer-gripper.xml")
    worldbody = element_tree.SubElement(root, "worldbody")
    element_tree.SubElement(
        worldbody,
        "light",
        name="key_light",
        pos="1.2 1.0 2.0",
        dir="-1 -1 -1",
        directional="true",
    )
    element_tree.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size="2 2 0.1",
        pos="0 0 -0.001",
        rgba="0.2 0.2 0.2 1",
    )
    table_body = element_tree.SubElement(
        worldbody, "body", name="tablelink", pos=_text(table_center)
    )
    element_tree.SubElement(
        table_body,
        "geom",
        name="tabletop",
        type="box",
        size=_text(table_half),
        rgba=_text(table_rgba),
        contype="1",
        conaffinity="1",
    )

    for index, landmark in enumerate(landmarks):
        _append_item(worldbody, landmark, table_top_z, "static", index)
    generated_objects = [
        _append_item(
            worldbody,
            item,
            table_top_z,
            item.get("motion", default_object_motion),
            index,
        )
        for index, item in enumerate(objects)
    ]

    keyframe = element_tree.SubElement(root, "keyframe")
    qpos = ARM_HOME + [0.0, 0.0]
    for item in generated_objects:
        if item["motion"] == "dynamic":
            qpos.extend(item["position"] + item["quaternion"])
    element_tree.SubElement(keyframe, "key", name="home", qpos=_text(qpos))
    visual = element_tree.SubElement(root, "visual")
    element_tree.SubElement(visual, "global", offwidth="1280", offheight="960")
    element_tree.SubElement(
        visual,
        "headlight",
        ambient="0.30 0.30 0.30",
        diffuse="0.75 0.75 0.75",
        specular="0.15 0.15 0.15",
    )

    _indent(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    element_tree.ElementTree(root).write(
        str(output_path), encoding="utf-8", xml_declaration=True
    )
    return output_path, generated_objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    output, objects = generate(args.config, args.output)
    print("generated: {}".format(output))
    print("objects: {}".format(",".join(item["name"] for item in objects)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
