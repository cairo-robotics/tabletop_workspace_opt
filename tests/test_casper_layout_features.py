#!/usr/bin/env python3

import os
import sys
import unittest
from types import SimpleNamespace


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from extract_casper_layout_features import extract_features
from generate_casper_pilot_layout import _early_surrogate


def args(**overrides):
    values = {
        "layout_key": "auto",
        "start_x": None,
        "start_y": None,
        "start_region_radius_m": 0.0,
        "start_samples_per_ring": 8,
        "start_sample_rings": 2,
        "object_radius_m": 0.03,
        "corridor_radius_m": 0.02,
        "early_path_fraction": 0.60,
        "prompt_image_count": 6,
        "early_observation_displacement_m": 0.025,
        "trajectory_position_noise_m": 0.008,
        "direction_confidence_sigma": 2.0,
        "direction_competitor_angle_deg": 20.0,
        "vlm_latency_sec": 2.5,
        "assumed_user_speed_mps": 0.06,
        "semantic_map_size_px": 512,
        "semantic_workspace_x_min": -1.0,
        "semantic_workspace_x_max": 1.0,
        "semantic_workspace_y_min": -1.0,
        "semantic_workspace_y_max": 1.0,
        "target_early_direction_snr": 0.8,
        "target_progress_advantage_snr": 0.08,
        "target_required_observation_displacement_m": 0.075,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class CasperLayoutFeaturesTest(unittest.TestCase):
    def test_detects_distractor_inside_target_corridor(self):
        layout = {
            "plate_xy": [0.0, 0.0],
            "objects": [
                {"candidate_id": "30", "object_name": "target", "position": {"x": 1.0, "y": 0.0}},
                {"candidate_id": "31", "object_name": "blocking", "position": {"x": 0.5, "y": 0.0}},
                {"candidate_id": "32", "object_name": "clear", "position": {"x": 0.0, "y": 1.0}},
            ],
        }

        result = extract_features(layout, args())
        target = next(row for row in result["per_goal"] if row["candidate_id"] == "30")

        self.assertEqual(target["nominal_angle_distractor_id"], "31")
        self.assertIn("31", target["nominal_crossing_ids"])
        self.assertLess(target["nominal_min_corridor_clearance_m"], 0.0)
        self.assertEqual(target["start_sample_crossing_probability"], 1.0)
        self.assertEqual(target["early_angular_competitor_count"], 1)
        self.assertEqual(target["early_target_rank"], 2)
        self.assertEqual(target["early_direction_snr"], 0.0)
        self.assertAlmostEqual(target["early_progress_advantage_m"], 0.0)

    def test_reads_optimizer_position_schema(self):
        layout = {
            "start_xy": [0.0, 0.0],
            "candidate_ids": ["30", "31"],
            "radii_m": [0.02, 0.04],
            "optimized_positions": {
                "30": {"object_name": "first", "xy": [0.5, 0.0]},
                "31": {"object_name": "second", "xy": [0.0, 0.5]},
            },
        }

        result = extract_features(layout, args())

        self.assertEqual(result["source_layout_key"], "optimized_positions")
        self.assertEqual(result["aggregate"]["candidate_count"], 2)
        self.assertAlmostEqual(result["per_goal"][0]["target_radius_m"], 0.02)
        self.assertAlmostEqual(result["per_goal"][1]["target_radius_m"], 0.04)
        self.assertGreater(result["aggregate"]["min_early_observed_pixel_displacement"], 0.0)

    def test_reports_sufficient_early_direction_evidence(self):
        layout = {
            "plate_xy": [0.0, 0.0],
            "objects": [
                {"candidate_id": "30", "object_name": "x_goal", "position": {"x": 0.5, "y": 0.0}},
                {"candidate_id": "31", "object_name": "y_goal", "position": {"x": 0.0, "y": 0.5}},
            ],
        }

        result = extract_features(layout, args())
        first = result["per_goal"][0]

        self.assertEqual(first["early_angular_competitor_count"], 0)
        self.assertGreater(first["early_direction_snr"], 1.0)
        self.assertGreater(first["early_progress_advantage_snr"], 0.0)
        self.assertGreater(result["aggregate"]["worst_goal_early_direction_snr_p05"], 1.0)
        self.assertLess(first["required_observation_displacement_m"], 0.025)
        self.assertEqual(first["start_sample_direction_sufficient_probability"], 1.0)

    def test_early_surrogate_penalizes_collinear_goals(self):
        collinear = {
            "plate_xy": [0.0, 0.0],
            "objects": [
                {"candidate_id": "30", "object_name": "near", "position": {"x": 0.4, "y": 0.0}},
                {"candidate_id": "31", "object_name": "far", "position": {"x": 0.7, "y": 0.0}},
            ],
        }
        separated = {
            "plate_xy": [0.0, 0.0],
            "objects": [
                {"candidate_id": "30", "object_name": "x_goal", "position": {"x": 0.5, "y": 0.0}},
                {"candidate_id": "31", "object_name": "y_goal", "position": {"x": 0.0, "y": 0.5}},
            ],
        }

        collinear_risk = _early_surrogate(extract_features(collinear, args()), args())
        separated_risk = _early_surrogate(extract_features(separated, args()), args())

        self.assertGreater(
            collinear_risk["worst_goal_risk"], separated_risk["worst_goal_risk"]
        )


if __name__ == "__main__":
    unittest.main()
