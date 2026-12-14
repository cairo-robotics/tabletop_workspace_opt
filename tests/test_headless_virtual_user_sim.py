import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shared_autonomy.headless_virtual_user_sim import (
    DEFAULT_LAYOUT, POLICIES, SimConfig, clamp_planar_angle, legacy_layout_to_headless,
    simulate_episode, validate_layout,
)


def test_default_layout_is_valid():
    validate_layout(DEFAULT_LAYOUT)


def test_complete_pipeline_presses_x_twice_and_grasps():
    config = SimConfig(user_direction_noise_rad=0.0, lapse_probability=0.0,
                       pregrasp_error_sigma_m=0.0)
    for policy in POLICIES:
        result = simulate_episode(DEFAULT_LAYOUT, 1, policy, 7, config)
        assert result["completed"]
        assert result["intent_correct"]
        assert result["grasp_success"]
        assert result["x_press_count"] == 2


def test_episode_is_deterministic_for_seed():
    first = simulate_episode(DEFAULT_LAYOUT, 0, "pomdp", 91, SimConfig())
    second = simulate_episode(DEFAULT_LAYOUT, 0, "pomdp", 91, SimConfig())
    assert first == second


def test_qmdp_defaults_match_ros_analytical_controller():
    config = SimConfig()
    assert config.qmdp_action_step_m == 0.025
    assert config.qmdp_distance_weight == 1.0
    assert config.qmdp_effort_weight == 0.05
    assert config.qmdp_deviation_weight == 0.05
    assert config.qmdp_assistance_blend == 0.35
    assert config.qmdp_action_directions == 8
    assert config.qmdp_grid_obstacle_cost == 30.0


def test_human_authority_guard_clamps_direction_and_preserves_speed():
    import numpy as np
    guarded, triggered, before = clamp_planar_angle([1.0, 0.0], [-1.0, 0.0], 60.0)
    assert triggered
    assert before == 180.0
    assert np.isclose(np.linalg.norm(guarded), 1.0)
    assert np.allclose(guarded, [0.5, np.sqrt(3.0) / 2.0])


def test_legacy_layout_adapter():
    payload = {
        "candidate_ids": ["30", "31"],
        "object_names": ["bread", "cheese"],
        "radii_m": [0.03, 0.04],
        "start_xy": [0.4, -0.3],
        "initial_positions": {
            "30": {"xy": [0.5, 0.0]},
            "31": {"xy": [0.7, 0.1]},
        },
    }
    layout = legacy_layout_to_headless(payload, "initial_positions")
    assert layout["objects"][1]["id"] == "31"
    assert layout["objects"][1]["radius_m"] == 0.04
