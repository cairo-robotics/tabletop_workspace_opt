#!/usr/bin/env python3
"""Shared geometry and trajectory utilities for offline CASPER optimization."""

import glob
import hashlib
import json
import math
import os


PICK_IDS = tuple(str(value) for value in range(30, 37))


def number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def read_jsonl(patterns):
    rows = []
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.expanduser(pattern)))
        paths.extend(matches or [os.path.expanduser(pattern)])
    for path in sorted(dict.fromkeys(paths)):
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_source_path"] = os.path.abspath(path)
                row["_line_no"] = line_no
                rows.append(row)
    return rows


def write_jsonl(path, rows):
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def xy(value):
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("position"), dict):
        value = value["position"]
    if isinstance(value.get("ee_position"), dict):
        value = value["ee_position"]
    x_value = number(value.get("x"))
    y_value = number(value.get("y"))
    return (x_value, y_value) if x_value is not None and y_value is not None else None


def candidate_positions(candidates, pick_only=True):
    output = {}
    for candidate in candidates or []:
        candidate_id = str(candidate.get("candidate_id") or candidate.get("label") or "")
        if pick_only and candidate_id not in PICK_IDS:
            continue
        position = xy(candidate)
        if position is not None:
            output[candidate_id] = position
    return output


def layout_fingerprint(candidates, resolution_m=0.02):
    scale = max(float(resolution_m), 1e-6)
    values = candidate_positions(candidates)
    payload = [
        (candidate_id, round(pos[0] / scale), round(pos[1] / scale))
        for candidate_id, pos in sorted(values.items())
    ]
    return hashlib.sha1(json.dumps(payload).encode("utf-8")).hexdigest()[:16]


def load_layout(path, default_radius_m=0.03):
    with open(os.path.expanduser(path), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    source = raw.get("objects")
    if not isinstance(source, list):
        positions = raw.get("optimized_positions") or raw.get("initial_positions")
        if not isinstance(positions, dict):
            raise ValueError("layout must contain objects or optimized_positions")
        source = [dict(value, candidate_id=str(key)) for key, value in positions.items()]
    objects = []
    for item in source:
        candidate_id = str(item.get("candidate_id") or "")
        position = xy(item)
        if candidate_id not in PICK_IDS or position is None:
            continue
        objects.append(
            {
                "candidate_id": candidate_id,
                "object_name": str(item.get("object_name") or item.get("name") or candidate_id),
                "category": str(item.get("category") or "sandwich_item"),
                "task_suitability": "pick",
                "radius_m": float(number(item.get("radius_m"), default_radius_m)),
                "position": {"x": position[0], "y": position[1], "z": number((item.get("position") or {}).get("z"), 0.0)},
            }
        )
    if len(objects) < 2:
        raise ValueError("layout contains fewer than two pick candidates")
    objects.sort(key=lambda item: int(item["candidate_id"]))
    start = raw.get("plate_xy") or raw.get("start_xy") or [0.51, -0.33]
    return raw, objects, (float(start[0]), float(start[1]))


def trajectory_points(history):
    points = []
    for index, sample in enumerate(history or []):
        position = xy(sample)
        if position is None:
            continue
        stamp = number(sample.get("stamp"), float(index))
        z_value = number((sample.get("ee_position") or sample).get("z"), 0.0)
        points.append((position[0], position[1], z_value, stamp))
    return points


def normalize_trajectory(history, goal_xy):
    points = trajectory_points(history)
    if len(points) < 2:
        return None
    start = points[0]
    dx = float(goal_xy[0]) - start[0]
    dy = float(goal_xy[1]) - start[1]
    distance = math.hypot(dx, dy)
    if distance < 1e-4:
        return None
    ex, ey = dx / distance, dy / distance
    px, py = -ey, ex
    start_stamp = points[0][3]
    samples = []
    for x_value, y_value, z_value, stamp in points:
        rx, ry = x_value - start[0], y_value - start[1]
        samples.append(
            {
                "t_sec": max(0.0, stamp - start_stamp),
                "u": (rx * ex + ry * ey) / distance,
                "v": (rx * px + ry * py) / distance,
                "z_offset_m": z_value - start[2],
            }
        )
    return {
        "source_start_xyz": [start[0], start[1], start[2]],
        "source_goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
        "source_goal_distance_m": distance,
        "duration_sec": samples[-1]["t_sec"],
        "samples": samples,
    }


def transplant_trajectory(primitive, start_xy, goal_xy):
    dx = float(goal_xy[0]) - float(start_xy[0])
    dy = float(goal_xy[1]) - float(start_xy[1])
    distance = math.hypot(dx, dy)
    if distance < 1e-4:
        return []
    ex, ey = dx / distance, dy / distance
    px, py = -ey, ex
    start_z = float((primitive.get("source_start_xyz") or [0.0, 0.0, 0.0])[2])
    output = []
    for sample in primitive.get("samples") or []:
        u_value = float(sample["u"])
        v_value = float(sample["v"])
        output.append(
            {
                "stamp": float(sample.get("t_sec") or 0.0),
                "ee_position": {
                    "x": float(start_xy[0]) + distance * (u_value * ex + v_value * px),
                    "y": float(start_xy[1]) + distance * (u_value * ey + v_value * py),
                    "z": start_z + float(sample.get("z_offset_m") or 0.0),
                },
            }
        )
    return output


def _angle(origin, first, second):
    ax, ay = first[0] - origin[0], first[1] - origin[1]
    bx, by = second[0] - origin[0], second[1] - origin[1]
    denom = math.hypot(ax, ay) * math.hypot(bx, by)
    if denom < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (ax * bx + ay * by) / denom))))


def _point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    value = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denom
    value = max(0.0, min(1.0, value))
    near = (start[0] + value * dx, start[1] + value * dy)
    return math.hypot(point[0] - near[0], point[1] - near[1])


def _point_segment_projection_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return 0.0, math.hypot(point[0] - start[0], point[1] - start[1])
    projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denom
    near = (start[0] + projection * dx, start[1] + projection * dy)
    return projection, math.hypot(point[0] - near[0], point[1] - near[1])


def feature_dict(candidates, target_id, history=None, summary=None, prompt_style=""):
    positions = candidate_positions(candidates)
    target_id = str(target_id)
    if target_id not in positions:
        return None
    points = trajectory_points(history)
    if len(points) >= 2:
        start = points[0][:2]
        end = points[-1][:2]
        duration = max(0.0, points[-1][3] - points[0][3])
        path_length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
    else:
        summary = summary or {}
        start_value = summary.get("start_xyz") or {}
        end_value = summary.get("end_xyz") or {}
        start = xy(start_value)
        end = xy(end_value)
        if start is None or end is None:
            return None
        duration = float(number(summary.get("duration_sec"), 0.0))
        path_length = float(number(summary.get("displacement_m"), math.hypot(end[0] - start[0], end[1] - start[1])))
    target = positions[target_id]
    candidate_by_id = {
        str(item.get("candidate_id") or ""): item
        for item in candidates
    }
    target_candidate = candidate_by_id.get(target_id) or {}
    start_distance = math.hypot(target[0] - start[0], target[1] - start[1])
    end_distance = math.hypot(target[0] - end[0], target[1] - end[1])
    move = (end[0] - start[0], end[1] - start[1])
    target_vector = (target[0] - start[0], target[1] - start[1])
    move_norm = math.hypot(*move)
    target_norm = math.hypot(*target_vector)
    alignment = 0.0 if move_norm * target_norm < 1e-9 else (move[0] * target_vector[0] + move[1] * target_vector[1]) / (move_norm * target_norm)
    distractors = [position for key, position in positions.items() if key != target_id]
    end_distances = sorted(math.hypot(pos[0] - end[0], pos[1] - end[1]) for pos in positions.values())
    target_rank = 1 + sum(value + 1e-9 < end_distance for value in end_distances)
    nearest_other = min((math.hypot(pos[0] - end[0], pos[1] - end[1]) for pos in distractors), default=end_distance)
    angles = [_angle(start, target, pos) for pos in distractors]
    corridor = [_point_segment_distance(pos, start, end) for pos in distractors]
    goal_corridor = [
        distance_value
        for projection, distance_value in (
            _point_segment_projection_distance(pos, start, target)
            for pos in distractors
        )
        if 0.05 < projection < 0.95
    ]
    pair_distances = []
    values = list(positions.values())
    for index, first in enumerate(values):
        pair_distances.extend(math.hypot(first[0] - second[0], first[1] - second[1]) for second in values[index + 1:])
    radial_distances = [math.hypot(pos[0] - start[0], pos[1] - start[1]) for pos in values]
    radial_mean = sum(radial_distances) / float(len(radial_distances))
    radial_std = math.sqrt(sum((value - radial_mean) ** 2 for value in radial_distances) / float(len(radial_distances)))
    layout_angles = [math.atan2(pos[1] - start[1], pos[0] - start[0]) for pos in values]
    angular_gaps = [
        abs((first - second + math.pi) % (2.0 * math.pi) - math.pi)
        for index, first in enumerate(layout_angles)
        for second in layout_angles[index + 1:]
    ]
    features = {
        "prompt_style": str(prompt_style or "unknown"),
        "target_candidate_id": target_id,
        "target_object_name": str(target_candidate.get("object_name") or target_candidate.get("name") or target_id),
        "candidate_count": float(len(positions)),
        "trajectory_duration_sec": duration,
        "trajectory_displacement_m": move_norm,
        "trajectory_path_length_m": path_length,
        "target_start_distance_m": start_distance,
        "target_end_distance_m": end_distance,
        "target_progress_m": start_distance - end_distance,
        "target_motion_alignment": alignment,
        "target_end_rank": float(target_rank),
        "target_end_distance_margin_m": nearest_other - end_distance,
        "target_min_start_angle_deg": min(angles) if angles else 180.0,
        "min_distractor_observed_path_distance_m": min(corridor) if corridor else 1.0,
        "target_goal_corridor_min_center_distance_m": min(goal_corridor) if goal_corridor else 1.0,
        "target_goal_corridor_blocker_count_065m": float(sum(value < 0.065 for value in goal_corridor)),
        "mean_pair_distance_m": sum(pair_distances) / len(pair_distances) if pair_distances else 0.0,
        "min_pair_distance_m": min(pair_distances) if pair_distances else 0.0,
        "layout_radial_distance_range_m": max(radial_distances) - min(radial_distances),
        "layout_radial_distance_std_m": radial_std,
        "target_start_distance_offset_from_layout_mean_m": start_distance - radial_mean,
        "layout_min_angular_separation_deg": math.degrees(min(angular_gaps)) if angular_gaps else 180.0,
    }
    # Stable per-candidate geometry lets a second surrogate reproduce which
    # candidate the VLM selects, not only whether that selection is correct.
    for candidate_id in sorted(positions, key=lambda value: int(value) if value.isdigit() else value):
        position = positions[candidate_id]
        candidate_start_distance = math.hypot(position[0] - start[0], position[1] - start[1])
        candidate_end_distance = math.hypot(position[0] - end[0], position[1] - end[1])
        candidate_vector = (position[0] - start[0], position[1] - start[1])
        candidate_norm = math.hypot(*candidate_vector)
        candidate_alignment = (
            0.0
            if move_norm * candidate_norm < 1e-9
            else (move[0] * candidate_vector[0] + move[1] * candidate_vector[1])
            / (move_norm * candidate_norm)
        )
        prefix = "candidate_{}_".format(candidate_id)
        features[prefix + "present"] = 1.0
        features[prefix + "start_distance_m"] = candidate_start_distance
        features[prefix + "end_distance_m"] = candidate_end_distance
        features[prefix + "progress_m"] = candidate_start_distance - candidate_end_distance
        features[prefix + "motion_alignment"] = candidate_alignment
        features[prefix + "observed_path_distance_m"] = _point_segment_distance(position, start, end)
    return features


def candidate_choice_feature_dict(candidates, candidate_id, history=None, summary=None, prompt_style=""):
    """Return shared candidate utility features without intended-goal leakage."""
    features = feature_dict(
        candidates,
        candidate_id,
        history=history,
        summary=summary,
        prompt_style=prompt_style,
    )
    if features is None:
        return None
    output = {
        key: value
        for key, value in features.items()
        if not key.startswith("candidate_")
        and key not in ("target_candidate_id", "target_object_name")
    }
    candidate_by_id = {
        str(item.get("candidate_id") or ""): item
        for item in candidates
    }
    candidate = candidate_by_id.get(str(candidate_id)) or {}
    output["choice_candidate_id"] = str(candidate_id)
    output["choice_object_name"] = str(
        candidate.get("object_name") or candidate.get("name") or candidate_id
    )
    return output
