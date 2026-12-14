import copy
import runpy
from pathlib import Path

import numpy as np


def load_functions():
    return runpy.run_path(str(
        Path(__file__).resolve().parents[1]
        / "scripts" / "analyze_start_averaged_observability.py"))


def example_layout():
    return {
        "start_pose": [0.0, 0.0, 0.42],
        "objects": [
            {"pregrasp_pose": [1.0, 0.0, 0.4]},
            {"pregrasp_pose": [0.0, 1.0, 0.4]},
            {"pregrasp_pose": [-1.0, 0.0, 0.4]},
        ],
    }


def test_start_average_does_not_modify_layout():
    namespace = load_functions()
    layout = example_layout()
    before = copy.deepcopy(layout)
    result = namespace["start_averaged_observability"](
        layout, [[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0]])
    assert layout == before
    assert len(result["per_start"]) == 3
    expected = np.mean([
        row["J_obs_mean_nearest_angle_deg"] for row in result["per_start"]])
    assert abs(result["mean_J_obs_deg"] - expected) < 1.0e-12


def test_identical_offsets_reproduce_nominal_score():
    namespace = load_functions()
    layout = example_layout()
    nominal = namespace["geometry_observability_at_start"](layout, [0.0, 0.0])
    averaged = namespace["start_averaged_observability"](
        layout, [[0.0, 0.0], [0.0, 0.0]])
    assert abs(
        averaged["mean_J_obs_deg"] - nominal["mean_target_nearest_angle_deg"]
    ) < 1.0e-12
