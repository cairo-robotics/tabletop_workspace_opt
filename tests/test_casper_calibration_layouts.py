#!/usr/bin/env python3

import os
import random
import sys
import unittest
from types import SimpleNamespace


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from generate_casper_calibration_layouts import (
    _design_features,
    _is_label_safe,
    _label_safe_bounds,
    _sample_feasible_seed,
)
from generate_casper_structured_calibration_layouts import structured_anchors
from generate_casper_pairwise_calibration_layouts import shifted_layout


class CasperCalibrationLayoutSafetyTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            x_min=0.25,
            x_max=0.85,
            y_min=-0.30,
            y_max=0.30,
            label_safe_margin_m=0.05,
        )

    @staticmethod
    def _object(x, y, radius=0.03):
        return {"xy": (x, y), "radius_m": radius}

    def test_safe_bounds_include_camera_inset(self):
        bounds = _label_safe_bounds(self.args)
        for key, expected in {
            "x_min": 0.30,
            "x_max": 0.80,
            "y_min": -0.25,
            "y_max": 0.25,
        }.items():
            self.assertAlmostEqual(bounds[key], expected)

    def test_rejects_object_whose_radius_touches_original_bev_edge(self):
        self.assertFalse(_is_label_safe([self._object(0.50, 0.269)], self.args))

    def test_accepts_object_fully_inside_inset(self):
        self.assertTrue(_is_label_safe([self._object(0.50, 0.20)], self.args))

    def test_design_features_include_primary_target_density(self):
        features = {
            "aggregate": {"mean_target_distance_m": 0.3},
            "per_goal": [{
                "candidate_id": "30",
                "robust_angle_p05_deg": 11.0,
                "robust_early_direction_snr_p05": 0.7,
                "robust_progress_advantage_snr_p05": 0.2,
                "early_angular_competitor_count": 2,
                "start_sample_crossing_probability": 0.4,
                "start_sample_target_nearest_probability": 0.6,
                "robust_required_observation_displacement_m": 0.05,
            }],
        }
        objects = [
            {"candidate_id": "30", "xy": (0.0, 0.0), "radius_m": 0.03},
            {"candidate_id": "31", "xy": (0.10, 0.0), "radius_m": 0.03},
            {"candidate_id": "32", "xy": (0.30, 0.0), "radius_m": 0.03},
        ]

        row = _design_features(features, objects, "30", 0.18)

        self.assertEqual(row["primary_neighbor_count"], 1)
        self.assertAlmostEqual(row["primary_nearest_surface_clearance_m"], 0.04)
        self.assertAlmostEqual(row["primary_robust_angle_p05_deg"], 11.0)
        self.assertAlmostEqual(row["primary_target_nearest_probability"], 0.6)

    def test_feasible_seed_repairs_multiple_out_of_bounds_objects(self):
        args = SimpleNamespace(
            x_min=0.0,
            x_max=1.0,
            y_min=0.0,
            y_max=1.0,
            label_safe_margin_m=0.1,
            max_displacement_m=0.3,
            plate_radius_m=0.05,
            plate_clearance_m=0.02,
            max_pick_distance_m=2.0,
            min_surface_clearance_m=0.04,
        )
        template = [
            {"candidate_id": "30", "xy": (0.04, 0.20), "radius_m": 0.03},
            {"candidate_id": "31", "xy": (0.96, 0.50), "radius_m": 0.03},
            {"candidate_id": "32", "xy": (0.50, 0.96), "radius_m": 0.03},
        ]

        repaired = _sample_feasible_seed(
            template,
            (0.5, 0.5),
            random.Random(7),
            args,
            attempts=500,
        )

        self.assertTrue(_is_label_safe(repaired, args))
        self.assertEqual([row["candidate_id"] for row in repaired], ["30", "31", "32"])

    def test_structured_two_rows_are_not_radial_ring_samples(self):
        args = SimpleNamespace(
            x_min=0.25,
            x_max=0.85,
            y_min=-0.30,
            y_max=0.30,
            label_safe_margin_m=0.05,
            object_radius_m=0.03,
            reserve_m=0.015,
        )

        anchors = structured_anchors("two_rows", args)

        self.assertEqual(len(anchors), 7)
        self.assertEqual(len(set(round(y, 6) for _x, y in anchors)), 2)

    def test_latin_identity_rotation_covers_every_anchor_once(self):
        objects = [
            {
                "candidate_id": str(30 + index),
                "object_name": "object_{}".format(index),
                "radius_m": 0.03,
                "position": {"x": float(index), "y": 0.0, "z": 0.0},
            }
            for index in range(7)
        ]
        anchors = [(float(index), 1.0) for index in range(7)]
        coverage = {item["candidate_id"]: set() for item in objects}
        for shift in range(7):
            for item in shifted_layout(objects, anchors, shift):
                coverage[item["candidate_id"]].add(item["calibration_anchor_index"])
        self.assertTrue(all(values == set(range(7)) for values in coverage.values()))


if __name__ == "__main__":
    unittest.main()
