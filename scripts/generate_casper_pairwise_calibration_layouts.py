#!/usr/bin/env python3
"""Generate identity-balanced, non-radial CASPER calibration layouts."""

import argparse
import json
import math
import os
import sys

from casper_offline_common import load_layout


def distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def anchor_order(objects, start_xy):
    """Use a stable radial/angular order so every identity visits every rank."""
    anchors = [
        (float(item["position"]["x"]), float(item["position"]["y"]))
        for item in objects
    ]
    return sorted(
        anchors,
        key=lambda point: (
            distance(start_xy, point),
            math.atan2(point[1] - start_xy[1], point[0] - start_xy[0]),
        ),
    )


def shifted_layout(objects, anchors, shift):
    rows = []
    for identity_index, item in enumerate(objects):
        anchor_index = (identity_index + shift) % len(anchors)
        x_value, y_value = anchors[anchor_index]
        row = dict(item)
        row["position"] = {
            "x": x_value,
            "y": y_value,
            "z": float(item.get("position", {}).get("z", 0.0)),
        }
        row["calibration_anchor_index"] = anchor_index
        rows.append(row)
    return rows


def validate(objects, start_xy, plate_radius_m, min_surface_clearance_m, plate_clearance_m):
    for index, first in enumerate(objects):
        first_xy = (first["position"]["x"], first["position"]["y"])
        required_plate = plate_radius_m + first["radius_m"] + plate_clearance_m
        if distance(first_xy, start_xy) < required_plate:
            return False, "plate_clearance"
        for second in objects[index + 1:]:
            second_xy = (second["position"]["x"], second["position"]["y"])
            required_pair = (
                first["radius_m"] + second["radius_m"] + min_surface_clearance_m
            )
            if distance(first_xy, second_xy) < required_pair:
                return False, "object_clearance"
    return True, ""


def draw_overview(path, layouts, start_xy, plate_radius_m):
    import matplotlib.pyplot as plt
    from matplotlib import patches

    columns = 4
    rows = int(math.ceil(len(layouts) / float(columns)))
    figure, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 4.4 * rows), squeeze=False)
    colors = plt.get_cmap("tab10")
    for axis_index, axis in enumerate(axes.flat):
        if axis_index >= len(layouts):
            axis.axis("off")
            continue
        layout = layouts[axis_index]
        axis.add_patch(patches.Circle(start_xy, plate_radius_m, fill=False, color="black"))
        axis.plot(start_xy[0], start_xy[1], marker="*", color="black", markersize=10)
        for item in layout["objects"]:
            candidate_index = int(item["candidate_id"]) - 30
            center = (item["position"]["x"], item["position"]["y"])
            axis.add_patch(patches.Circle(
                center,
                item["radius_m"],
                facecolor=colors(candidate_index % 10),
                edgecolor="#333333",
                alpha=0.75,
            ))
            axis.text(center[0], center[1], item["object_name"], ha="center", va="center", fontsize=7)
        axis.set_title("Latin shift {}".format(layout["latin_shift"]))
        axis.set_xlim(0.20, 0.90)
        axis.set_ylim(-0.40, 0.45)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-layout", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shifts", default="0,1,2,3,4,5,6")
    parser.add_argument("--plate-radius-m", type=float, default=0.075)
    parser.add_argument("--plate-clearance-m", type=float, default=0.02)
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.035)
    args = parser.parse_args()

    source, objects, start_xy = load_layout(args.anchor_layout)
    if len(objects) != 7:
        raise ValueError("pairwise calibration requires exactly seven candidates")
    shifts = sorted(set(int(value.strip()) % 7 for value in args.shifts.split(",") if value.strip()))
    if not shifts:
        raise ValueError("--shifts must contain at least one integer")
    anchors = anchor_order(objects, start_xy)
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    layouts = []
    coverage = {item["candidate_id"]: [] for item in objects}
    for shift in shifts:
        shifted = shifted_layout(objects, anchors, shift)
        valid, reason = validate(
            shifted,
            start_xy,
            args.plate_radius_m,
            args.min_surface_clearance_m,
            args.plate_clearance_m,
        )
        if not valid:
            raise RuntimeError("shift {} is invalid: {}".format(shift, reason))
        condition_id = "casper_pairwise_latin_shift_{:02d}".format(shift)
        layout = {
            "version": "casper_pairwise_calibration_layout_v1",
            "condition_id": condition_id,
            "method": "latin_identity_rotation_on_fixed_nonradial_anchors",
            "latin_shift": shift,
            "coordinate_frame": source.get("coordinate_frame", "base"),
            "plate_xy": list(start_xy),
            "plate_radius_m": float(args.plate_radius_m),
            "source_layout": os.path.abspath(os.path.expanduser(args.anchor_layout)),
            "objects": shifted,
        }
        path = os.path.join(output_dir, "layout_shift_{:02d}.json".format(shift))
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(layout, handle, indent=2, sort_keys=True)
            handle.write("\n")
        for item in shifted:
            coverage[item["candidate_id"]].append({
                "shift": shift,
                "anchor_index": item["calibration_anchor_index"],
                "start_distance_m": distance(
                    start_xy,
                    (item["position"]["x"], item["position"]["y"]),
                ),
            })
        layouts.append(dict(layout, layout_json=path))

    overview_path = os.path.join(output_dir, "pairwise_calibration_overview.png")
    draw_overview(overview_path, layouts, start_xy, args.plate_radius_m)
    manifest = {
        "version": "casper_pairwise_calibration_manifest_v1",
        "method": "latin_identity_rotation_on_fixed_nonradial_anchors",
        "source_layout": os.path.abspath(os.path.expanduser(args.anchor_layout)),
        "plate_xy": list(start_xy),
        "anchor_positions": [{"x": point[0], "y": point[1]} for point in anchors],
        "layouts": [
            {
                "condition_id": item["condition_id"],
                "latin_shift": item["latin_shift"],
                "layout_json": item["layout_json"],
            }
            for item in layouts
        ],
        "identity_anchor_coverage": coverage,
        "overview_image": overview_path,
        "warning": "Calibration layouts only; do not treat them as optimized layouts.",
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "layouts": len(layouts),
        "manifest": manifest_path,
        "overview_image": overview_path,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
