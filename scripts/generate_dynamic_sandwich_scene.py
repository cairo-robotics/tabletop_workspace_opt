#!/usr/bin/env python3
"""Convert the sandwich training scene's mocap foods to dynamic free bodies."""

import argparse
import xml.etree.ElementTree as ET


OBJECTS = (
    "bread_bottom", "beef_patty", "tomato", "onion", "cheese", "bread_top", "lettuce",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="src/assets/scene_sandwich_training.xml")
    parser.add_argument("--output", default="src/assets/scene_sandwich_dynamic.xml")
    args = parser.parse_args()
    tree = ET.parse(args.input)
    root = tree.getroot()
    converted = []
    for body in root.findall("./worldbody/body"):
        name = body.get("name", "")
        if name not in OBJECTS:
            continue
        body.attrib.pop("mocap", None)
        joint = ET.Element("joint", {
            "name": name + "_joint", "type": "free", "limited": "false",
            "damping": "0.002", "armature": "0.0001",
        })
        inertial = ET.Element("inertial", {
            "mass": "0.035", "diaginertia": "0.00008 0.00008 0.00008", "pos": "0 0 0",
        })
        body.insert(0, inertial)
        body.insert(0, joint)
        converted.append(name)
    if set(converted) != set(OBJECTS):
        raise RuntimeError("missing objects: {}".format(sorted(set(OBJECTS) - set(converted))))
    # The source keyframe contains only the 7 arm and 2 gripper joints. Free
    # object joints expand nq, and the environment sets the arm state itself.
    for keyframe in list(root.findall("keyframe")):
        root.remove(keyframe)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    print("converted {} objects -> {}".format(len(converted), args.output))


if __name__ == "__main__":
    main()
