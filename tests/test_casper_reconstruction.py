#!/usr/bin/env python3

import os
import sys
import tempfile
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from casper_lite_evaluator import build_prompt
from render_casper_visual_prompts import render_semantic_map


class CasperReconstructionTest(unittest.TestCase):
    def test_realtime_prompt_uses_ordered_forced_choice_sequence(self):
        episode = {
            "instruction": "Infer which object the user intends to pick.",
            "task_type": "select_sandwich_item",
            "prompt_style": "realtime_motion",
            "prompt_image_mode": "semantic_only",
            "image_history_paths": ["/tmp/old.jpg", "/tmp/middle.jpg", "/tmp/new.jpg"],
            "trajectory_summary": {
                "available": True,
                "delta_xyz": {"x": 0.1, "y": 0.02, "z": 0.0},
                "displacement_m": 0.102,
                "duration_sec": 2.0,
            },
            "task_history": [],
            "candidates": [
                {"candidate_id": "35", "object_name": "bread_top", "task_type": "select_sandwich_item"},
                {"candidate_id": "31", "object_name": "beef_patty", "task_type": "select_sandwich_item"},
            ],
        }

        prompt = build_prompt(episode)

        self.assertNotIn("no_intent", prompt)
        self.assertLess(prompt.index("/tmp/old.jpg"), prompt.index("/tmp/new.jpg"))
        self.assertLess(prompt.index("candidate_id=31"), prompt.index("candidate_id=35"))
        self.assertIn("Independent vote agreement handles uncertainty", prompt)

    def test_semantic_map_accepts_fixed_workspace_bounds(self):
        row = {
            "semantic_workspace_bounds": {
                "x_min": 0.2,
                "x_max": 0.9,
                "y_min": -0.4,
                "y_max": 0.45,
            },
            "trajectory_history": [
                {"ee_position": {"x": 0.5, "y": -0.3, "z": 0.2}},
                {"ee_position": {"x": 0.55, "y": -0.1, "z": 0.2}},
            ],
            "candidates": [
                {"candidate_id": "35", "position": {"x": 0.65, "y": 0.1}, "category": "sandwich_bread"},
                {"candidate_id": "31", "position": {"x": 0.45, "y": 0.1}, "category": "sandwich_filling"},
            ],
        }
        with tempfile.TemporaryDirectory() as output_dir:
            path = render_semantic_map(row, output_dir, size_px=256)
            self.assertTrue(path)
            self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
