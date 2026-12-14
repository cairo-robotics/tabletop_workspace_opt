import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts" / "virtual_user_sa_benchmark.py"
SPEC = importlib.util.spec_from_file_location("virtual_user_sa_benchmark", SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def test_disturbances_are_deterministic():
    config = BENCH.Config(max_steps=5)
    first = BENCH.make_disturbances(7, config)
    second = BENCH.make_disturbances(7, config)
    assert np.array_equal(first["angle_noise"], second["angle_noise"])
    assert np.array_equal(first["lapse"], second["lapse"])


def test_noise_free_manual_user_reaches_every_goal():
    config = BENCH.Config(direction_noise_rad=0.0, lapse_probability=0.0)
    goal_ids = list(BENCH.DEFAULT_LAYOUT["goals"])
    goals = np.asarray([BENCH.DEFAULT_LAYOUT["goals"][key] for key in goal_ids])
    start = np.asarray(BENCH.DEFAULT_LAYOUT["start"])
    disturbances = BENCH.make_disturbances(1, config)
    for true_index in range(len(goals)):
        result = BENCH.run_episode(
            "manual", true_index, goal_ids, goals, start, disturbances, config)
        assert result["success"]
        assert result["final_true_goal_probability"] > 0.9


def test_benchmark_is_paired_and_contains_all_policies():
    rows = BENCH.run_benchmark(BENCH.DEFAULT_LAYOUT, 2, 11, BENCH.Config())
    assert len(rows) == 3 * 2 * 3
    groups = {}
    for row in rows:
        groups.setdefault(row["episode_id"], []).append(row)
    assert all({row["policy"] for row in group} == set(BENCH.POLICIES)
               for group in groups.values())
    assert all(len({row["episode_seed"] for row in group}) == 1
               for group in groups.values())


def test_path_efficiency_is_bounded():
    rows = BENCH.run_benchmark(BENCH.DEFAULT_LAYOUT, 1, 19, BENCH.Config())
    assert all(0.0 <= row["path_efficiency"] <= 1.0 for row in rows)
