import numpy as np


def test_episode_metrics_use_commit_rule_failure_cap_and_wrong_time():
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    from evaluate_heldout_learned_intent_decoder import episode_rows

    probabilities = np.asarray([[
        [0.05, 0.90, 0.05],  # confident and wrong for 0.05 s
        [0.90, 0.05, 0.05],
        [0.90, 0.05, 0.05],  # reaches 0.10 s commit delay here
        [0.90, 0.05, 0.05],
    ]], dtype=np.float32)
    data = {
        "target_index": np.asarray([0]),
        "time_sec": np.asarray([[0.05, 0.10, 0.15, 0.20]], dtype=np.float32),
        "layout_id": np.asarray(["layout"]),
        "intended_goal_id": np.asarray(["30"]),
        "simulation_seed": np.asarray([7]),
        "repetition": np.asarray([0]),
        "episode_id": np.asarray(["episode"]),
        "requested_start_xy": np.asarray([[0.4, -0.3]], dtype=np.float32),
        "actual_start_xy": np.asarray([[0.4, -0.3]], dtype=np.float32),
    }
    row = episode_rows(
        probabilities, data, "test", 0.7, 0.2, 0.10, 30.0)[0]
    assert row["intent_correct_at_commit"] == 1.0
    assert abs(row["commit_time_sec"] - 0.15) < 1e-6
    assert abs(row["first_correct_confident_sec_capped"] - 0.10) < 1e-6
    assert abs(row["wrong_confident_time_sec"] - 0.05) < 1e-6


def test_missing_correct_confidence_receives_thirty_second_cap():
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    from evaluate_heldout_learned_intent_decoder import episode_rows

    probabilities = np.asarray([[[0.05, 0.90, 0.05]] * 4], dtype=np.float32)
    data = {
        "target_index": np.asarray([0]),
        "time_sec": np.asarray([[0.05, 0.10, 0.15, 0.20]], dtype=np.float32),
        "layout_id": np.asarray(["layout"]),
        "intended_goal_id": np.asarray(["30"]),
        "simulation_seed": np.asarray([7]),
        "repetition": np.asarray([0]),
        "episode_id": np.asarray(["episode"]),
        "requested_start_xy": np.asarray([[0.4, -0.3]], dtype=np.float32),
        "actual_start_xy": np.asarray([[0.4, -0.3]], dtype=np.float32),
    }
    row = episode_rows(
        probabilities, data, "test", 0.7, 0.2, 0.10, 30.0)[0]
    assert row["intent_correct_at_commit"] == 0.0
    assert row["first_correct_confident_sec_capped"] == 30.0
    assert abs(row["wrong_confident_time_sec"] - 0.20) < 1e-6

