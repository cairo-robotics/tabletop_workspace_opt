#!/usr/bin/env python3

import os
import subprocess
import sys
import unittest
from unittest import mock


PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PACKAGE_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from casper_lite_evaluator import CommandBackend
from render_counterfactual_casper_replay import truncate_trajectory_at_progress


class CommandBackendTest(unittest.TestCase):
    def test_timeout_returns_failed_vote(self):
        backend = CommandBackend("predict-one", timeout_sec=20.0)
        episode = {"candidates": [{"candidate_id": "30"}]}

        with mock.patch(
            "casper_lite_evaluator.subprocess.run",
            side_effect=subprocess.TimeoutExpired("predict-one", 20.0),
        ):
            prediction = backend.predict(episode, "prompt")

        self.assertEqual(prediction["intent_id"], "")
        self.assertEqual(prediction["confidence"], 0.0)
        self.assertIn("timed out after 20.0s", prediction["reason"])

    def test_trajectory_progress_excludes_endpoint(self):
        trajectory = [
            {"ee_position": {"x": float(index), "y": 0.0}}
            for index in range(5)
        ]

        prefix = truncate_trajectory_at_progress(trajectory, 0.5)

        self.assertEqual(len(prefix), 3)
        self.assertEqual(prefix[-1]["ee_position"]["x"], 2.0)


if __name__ == "__main__":
    unittest.main()
