#!/usr/bin/env python3
"""Generate the six-candidate breakfast scene from existing textured assets."""

import argparse
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "scenes" / "scene_breakfast_3x3.yaml"
ARM_HOME = [0.0, -1.1775, 0.0, 2.1761, 0.0, 0.5663, 3.3124, 0.0, 0.0]

TEMPLATES = {
    "cereal": {
        "body_prefix": "cereal_0_",
        "z": 1.068,
        "collision_geom": "cereal_box",
    },
    "milk": {
        "body_prefix": "milk_carton_0_",
        "z": 1.091,
        "collision_geom": "milk_box",
    },
}


def numbers(values):
    return " ".join("{:.8g}".format(float(value)) for value in values)


def resolve_from_config(config_path, relative_path):
    return (config_path.parent / relative_path).resolve()


def find_body(worldbody, prefix):
    for body in worldbody.findall("body"):
        if body.get("name", "").startswith(prefix):
            return body
    raise ValueError("Could not find template body with prefix '{}'".format(prefix))


def generate(config_path):
    config_path = Path(config_path).expanduser().resolve()
    scene = yaml.safe_load(config_path.read_text())["scene"]
    source_path = resolve_from_config(config_path, scene["source_xml"])
    output_path = resolve_from_config(config_path, scene["output_xml"])

    tree = ET.parse(str(source_path))
    root = tree.getroot()
    root.set("model", scene.get("name", "scene_breakfast_3x3"))
    worldbody = root.find("worldbody")
    assets = root.findall("asset")
    if worldbody is None or not assets:
        raise ValueError("Source XML is missing worldbody or asset")
    templates = {
        key: copy.deepcopy(find_body(worldbody, spec["body_prefix"]))
        for key, spec in TEMPLATES.items()
    }
    # The legacy XML still references Scene-003 meshes, but those OBJ/texture
    # files are not shipped in this workspace. Remove that asset block and use
    # the original collision dimensions as visible primitive geometry. This
    # preserves the physical scale and keeps the generated scene self-contained.
    root.remove(assets[0])

    # Retain the table and bowl; replace legacy breakfast objects with six candidates.
    bowl = find_body(worldbody, "bowl_0_")
    bowl_xy = scene.get("bowl_xy", [0.32, 0.38])
    bowl_pos = [float(bowl_xy[0]), float(bowl_xy[1]), float(bowl.get("pos").split()[2])]
    bowl.set("pos", numbers(bowl_pos))
    for joint in list(bowl.findall("freejoint")):
        bowl.remove(joint)
    for geom in list(bowl.findall("geom")):
        if geom.get("type") == "mesh":
            bowl.remove(geom)
        else:
            geom.set("rgba", "0.92 0.95 0.98 1")
    for body in list(worldbody.findall("body")):
        if body is bowl or body.get("name") == "tablelink":
            continue
        worldbody.remove(body)

    generated = []
    for index, candidate in enumerate(scene["candidates"]):
        template_key = candidate["template"]
        spec = TEMPLATES[template_key]
        body = copy.deepcopy(templates[template_key])
        body.set("name", candidate["name"])
        body.set("mocap", "true")
        for joint in list(body.findall("freejoint")):
            body.remove(joint)
        xy = [float(value) for value in candidate["xy"]]
        body.set("pos", numbers([xy[0], xy[1], spec["z"]]))
        yaw = math.radians(float(candidate.get("yaw_deg", 0.0)))
        body.set("quat", numbers([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]))

        collision_geom = None
        for geom in list(body.findall("geom")):
            if geom.get("type") == "mesh":
                body.remove(geom)
            elif geom.get("name") == spec["collision_geom"]:
                collision_geom = geom
        if collision_geom is None:
            raise ValueError("Missing collision geom for {}".format(candidate["name"]))
        collision_geom.set("name", "{}_collision".format(candidate["name"]))
        collision_geom.set("rgba", numbers(candidate["tint"]))
        # A lighter inset top panel makes the cartons readable from an elevated
        # operator view without changing their collision geometry.
        if template_key == "milk":
            top_tint = [min(1.0, float(value) + 0.18) for value in candidate["tint"][:3]] + [1.0]
            ET.SubElement(
                body,
                "geom",
                name="{}_top_panel".format(candidate["name"]),
                type="box",
                size="0.043 0.026 0.012",
                pos="0 0 0.158",
                rgba=numbers(top_tint),
                contype="0",
                conaffinity="0",
            )
        worldbody.append(body)
        generated.append((candidate["name"], xy, spec["z"]))

    keyframe = root.find("keyframe")
    if keyframe is None:
        keyframe = ET.SubElement(root, "keyframe")
    for child in list(keyframe):
        keyframe.remove(child)
    ET.SubElement(keyframe, "key", name="home", qpos=numbers(ARM_HOME))

    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)
    return source_path, output_path, generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    source, output, generated = generate(args.config)
    print("source: {}".format(source))
    print("generated: {}".format(output))
    print("candidates: {}".format(", ".join(name for name, _, _ in generated)))


if __name__ == "__main__":
    main()
