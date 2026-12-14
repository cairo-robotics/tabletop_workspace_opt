#!/usr/bin/env python3

import math
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from casper_offline_common import (
    candidate_choice_feature_dict,
    feature_dict,
    normalize_trajectory,
    transplant_trajectory,
)
from casper_lite_evaluator import load_replay_episodes
from optimize_casper_layout_offline import (
    apply_motion_score_calibration,
    candidate_probabilities,
    candidate_motion_score,
    corridor_metrics,
    diverse_shortlist,
    early_response_metrics,
    evaluate_analytical,
    layout_rms_distance,
    motion_progress_indices,
    ood_metrics,
    proposal,
    primitives_by_target,
    robust_start_points,
    select_balanced_primitives,
    task_stages,
    trajectory_ambiguity_row,
)
from train_casper_outcome_surrogate import (
    choice_probabilities,
    fit_conditional_choice,
    fit_pairwise_choice,
    fit_ood_scaler,
    grouped_layout_ranking_validation,
    is_system_prediction_failure,
)
from render_counterfactual_casper_replay import motion_spaced_indices, select_primitives


class IdentityScaler:
    def transform(self, matrix):
        return np.asarray(matrix, dtype=np.float64)


class SquaredDistanceModel:
    def mahalanobis(self, matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        return np.sum(matrix * matrix, axis=1)


class CasperOfflinePipelineTest(unittest.TestCase):
    def test_motion_score_calibration_overrides_optimizer_parameters(self):
        args = SimpleNamespace(
            score_alignment_weight=1.0,
            score_progress_weight=1.0,
            score_endpoint_weight=1.0,
            score_corridor_weight=1.0,
            required_score_margin=1.0,
            required_target_probability=1.0,
        )
        payload = {
            "version": "test",
            "recommended_optimizer_arguments": {
                "score_alignment_weight": 0.0,
                "score_progress_weight": 0.2,
                "score_endpoint_weight": 1.8,
                "score_corridor_weight": 0.9,
                "required_score_margin": 0.28,
                "required_target_probability": 0.34,
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as handle:
            json.dump(payload, handle)
            handle.flush()
            metadata = apply_motion_score_calibration(args, handle.name)
        self.assertAlmostEqual(args.score_endpoint_weight, 1.8)
        self.assertAlmostEqual(args.required_target_probability, 0.34)
        self.assertEqual(metadata["version"], "test")

    def test_task_stages_remove_completed_targets(self):
        stages = task_stages(["30", "31", "32", "34", "35"], ["30", "34", "31", "35"])
        self.assertEqual(stages[0], ("30", ["30", "31", "32", "34", "35"]))
        self.assertEqual(stages[1], ("34", ["31", "32", "34", "35"]))
        self.assertEqual(stages[2], ("31", ["31", "32", "35"]))
        self.assertEqual(stages[3], ("35", ["32", "35"]))

    def test_candidate_motion_score_prefers_candidate_aligned_with_motion(self):
        args = SimpleNamespace(
            score_alignment_weight=0.55,
            score_progress_weight=0.30,
            score_endpoint_weight=0.15,
            score_corridor_weight=0.10,
            score_displacement_gate_m=0.05,
            score_endpoint_scale_m=0.50,
            endpoint_margin_scale_m=0.10,
        )
        start = (0.0, 0.0)
        endpoint = (0.1, 0.0)
        aligned, aligned_terms = candidate_motion_score(
            start, endpoint, (1.0, 0.0), 0.0, args
        )
        orthogonal, orthogonal_terms = candidate_motion_score(
            start, endpoint, (0.0, 1.0), 0.0, args
        )

        self.assertGreater(aligned, orthogonal)
        self.assertAlmostEqual(aligned_terms["alignment"], 1.0)
        self.assertLess(orthogonal_terms["alignment"], 0.0)

    def test_candidate_motion_score_gates_endpoint_proximity_without_motion(self):
        args = SimpleNamespace(
            score_alignment_weight=0.55,
            score_progress_weight=0.30,
            score_endpoint_weight=0.15,
            score_corridor_weight=0.10,
            score_displacement_gate_m=0.05,
            score_endpoint_scale_m=0.50,
            endpoint_margin_scale_m=0.10,
        )
        near_score, near_terms = candidate_motion_score(
            (0.0, 0.0), (0.0, 0.0), (0.1, 0.0), 0.0, args
        )
        far_score, far_terms = candidate_motion_score(
            (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), 0.0, args
        )

        self.assertAlmostEqual(near_score, far_score)
        self.assertAlmostEqual(near_terms["gated_endpoint_proximity"], 0.0)
        self.assertAlmostEqual(far_terms["gated_endpoint_proximity"], 0.0)

    def test_target_probability_penalizes_additional_plausible_candidates(self):
        sparse = candidate_probabilities({"target": 1.0, "distractor": 0.8})
        dense = candidate_probabilities({
            "target": 1.0,
            "distractor": 0.8,
            "extra_1": 0.7,
            "extra_2": 0.6,
        })

        self.assertLess(dense["target"], sparse["target"])

    def test_robust_start_points_are_deterministic(self):
        points = robust_start_points((0.5, -0.2), 0.1, 5)
        self.assertEqual(len(points), 5)
        self.assertEqual(points[0], (0.5, -0.2))
        self.assertAlmostEqual(points[1][0], 0.6)
        self.assertAlmostEqual(points[1][1], -0.2)

    def test_analytical_objective_prefers_directionally_separated_layout(self):
        args = SimpleNamespace(
            object_radius_m=0.03,
            robust_start_radius_m=0.0,
            robust_start_samples=1,
            robust_position_tolerance_m=0.0,
            early_progress_values=[0.2, 0.35, 0.5, 0.65],
            required_endpoint_margin_m=0.0,
            trajectory_corridor_radius_m=0.035,
            corridor_projection_min=0.05,
            corridor_projection_max=0.95,
            required_angle_separation_deg=15.0,
            endpoint_margin_scale_m=0.1,
            required_visual_clearance_m=0.04,
            travel_scale_m=0.5,
            weight_analytical_first_separable=8.0,
            weight_analytical_worst_target=10.0,
            weight_analytical_angle=6.0,
            weight_analytical_worst_angle=4.0,
            weight_analytical_endpoint=8.0,
            weight_analytical_worst_endpoint=8.0,
            weight_analytical_corridor=6.0,
            weight_analytical_intrusion=4.0,
            weight_analytical_visual=4.0,
            weight_analytical_travel=0.0,
        )

        def objects(points):
            return [
                {
                    "candidate_id": str(30 + index),
                    "position": {"x": point[0], "y": point[1]},
                    "radius_m": 0.03,
                }
                for index, point in enumerate(points)
            ]

        aligned = objects([(0.30, 0.0), (0.50, 0.0), (0.0, 0.40)])
        separated = objects([(0.40, 0.0), (0.0, 0.40), (-0.40, 0.0)])

        aligned_score, aligned_metrics = evaluate_analytical(aligned, (0.0, 0.0), args)
        separated_score, separated_metrics = evaluate_analytical(separated, (0.0, 0.0), args)

        self.assertLess(separated_score, aligned_score)
        self.assertGreater(
            separated_metrics["angle_separation_min_deg"],
            aligned_metrics["angle_separation_min_deg"],
        )

    def test_balanced_primitive_selection_avoids_prefix_target_bias(self):
        primitives = [
            {"primitive_id": "30-a", "target_candidate_id": "30"},
            {"primitive_id": "30-b", "target_candidate_id": "30"},
            {"primitive_id": "31-a", "target_candidate_id": "31"},
            {"primitive_id": "34-a", "target_candidate_id": "34"},
        ]

        selected = select_primitives(primitives, 3, mode="balanced")

        self.assertEqual([item["primitive_id"] for item in selected], ["30-a", "31-a", "34-a"])

    def setUp(self):
        self.history = [
            {"stamp": 0.0, "ee_position": {"x": 0.0, "y": 0.0, "z": 0.2}},
            {"stamp": 1.0, "ee_position": {"x": 0.5, "y": 0.1, "z": 0.2}},
            {"stamp": 2.0, "ee_position": {"x": 1.0, "y": 0.0, "z": 0.2}},
        ]

    def test_shortlist_removes_near_duplicate_layouts(self):
        def layout(x_value):
            return [{"candidate_id": "30", "position": {"x": x_value, "y": 0.0}}]

        candidates = [
            {"objective": 1.0, "objects": layout(0.40)},
            {"objective": 1.1, "objects": layout(0.41)},
            {"objective": 1.2, "objects": layout(0.48)},
        ]
        selected = diverse_shortlist(candidates, size=3, min_distance_m=0.04)
        self.assertEqual([row["objective"] for row in selected], [1.0, 1.2])
        self.assertAlmostEqual(layout_rms_distance(layout(0.40), layout(0.48)), 0.08)

    def test_proposal_can_restart_from_calibrated_anchor(self):
        source = [{"candidate_id": "30", "radius_m": 0.03, "position": {"x": 0.4, "y": 0.0}}]
        anchor = [{"candidate_id": "30", "radius_m": 0.03, "position": {"x": 0.7, "y": 0.0}}]
        args = SimpleNamespace(
            restart_probability=1.0,
            mutation_sigma_m=0.0,
            objective_mode="surrogate",
            object_radius_m=0.03,
            x_min=0.2,
            x_max=0.9,
            y_min=-0.4,
            y_max=0.45,
            label_safe_margin_m=0.0,
        )
        import random
        candidate = proposal(source, source, random.Random(1), args, [anchor])
        self.assertAlmostEqual(candidate[0]["position"]["x"], 0.7)

    def test_replay_loader_preserves_temporal_visual_inputs(self):
        row = {
            "episode_id": "episode_1",
            "correct_candidate_id": "30",
            "candidates": [{"candidate_id": "30", "object_name": "bread_bottom"}],
            "image_path": "/tmp/new.jpg",
            "image_history_paths": ["/tmp/old.jpg", "/tmp/new.jpg"],
            "semantic_map_path": "/tmp/new.jpg",
            "prompt_image_mode": "semantic_only",
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as handle:
            import json
            json.dump(row, handle)
            handle.write("\n")
            path = handle.name
        try:
            episode = load_replay_episodes(path)[0]
        finally:
            os.unlink(path)
        self.assertEqual(episode["image_history_paths"], ["/tmp/old.jpg", "/tmp/new.jpg"])
        self.assertEqual(episode["semantic_map_path"], "/tmp/new.jpg")
        self.assertEqual(episode["prompt_image_mode"], "semantic_only")

    def test_corridor_metrics_detects_intermediate_candidate(self):
        objects = [
            {"candidate_id": "30", "radius_m": 0.03, "position": {"x": 1.0, "y": 0.0}},
            {"candidate_id": "31", "radius_m": 0.03, "position": {"x": 0.5, "y": 0.01}},
            {"candidate_id": "32", "radius_m": 0.03, "position": {"x": 0.5, "y": 0.3}},
        ]
        args = SimpleNamespace(
            corridor_projection_min=0.05,
            corridor_projection_max=0.95,
            trajectory_corridor_radius_m=0.035,
            object_radius_m=0.03,
        )
        metrics = corridor_metrics(objects, (0.0, 0.0), args)
        crossing_pairs = {
            (row["target_candidate_id"], row["blocker_candidate_id"])
            for row in metrics["corridor_crossings"]
        }
        self.assertIn(("30", "31"), crossing_pairs)
        self.assertGreater(metrics["corridor_total_intrusion_m"], 0.0)

    def test_motion_subsampling_does_not_repeat_initial_dwell(self):
        trajectory = [
            {"ee_position": {"x": 0.0, "y": 0.0}},
            {"ee_position": {"x": 0.0, "y": 0.0}},
            {"ee_position": {"x": 0.0, "y": 0.0}},
            {"ee_position": {"x": 0.5, "y": 0.0}},
            {"ee_position": {"x": 1.0, "y": 0.0}},
        ]
        indices = motion_spaced_indices(trajectory, 3)
        self.assertEqual(indices, [0, 3, 4])

    def test_trajectory_ambiguity_detects_misleading_endpoint(self):
        objects = [
            {"candidate_id": "30", "radius_m": 0.03, "position": {"x": 1.0, "y": 0.0}},
            {"candidate_id": "31", "radius_m": 0.03, "position": {"x": 0.5, "y": 0.0}},
        ]
        history = [
            {"ee_position": {"x": 0.0, "y": 0.0}},
            {"ee_position": {"x": 0.48, "y": 0.0}},
        ]
        args = SimpleNamespace(object_radius_m=0.03, trajectory_corridor_radius_m=0.035)
        row = trajectory_ambiguity_row(objects, "30", history, args)
        self.assertEqual(row["endpoint_misleading"], 1.0)
        self.assertEqual(row["path_clearance_violation"], 1.0)
        self.assertLess(row["endpoint_target_margin_m"], 0.0)

    def test_normalized_trajectory_transplants_rotation_and_scale(self):
        primitive = normalize_trajectory(self.history, (1.0, 0.0))
        transplanted = transplant_trajectory(primitive, (2.0, 3.0), (2.0, 5.0))
        self.assertAlmostEqual(transplanted[-1]["ee_position"]["x"], 2.0)
        self.assertAlmostEqual(transplanted[-1]["ee_position"]["y"], 5.0)
        self.assertAlmostEqual(transplanted[1]["ee_position"]["x"], 1.8)
        self.assertAlmostEqual(transplanted[1]["ee_position"]["y"], 4.0)

    def test_features_reward_motion_toward_target(self):
        candidates = [
            {"candidate_id": "30", "position": {"x": 1.0, "y": 0.0}},
            {"candidate_id": "31", "position": {"x": 0.0, "y": 1.0}},
        ]
        features = feature_dict(candidates, "30", history=self.history, prompt_style="action_candidates")
        self.assertGreater(features["target_progress_m"], 0.9)
        self.assertGreater(features["target_motion_alignment"], 0.99)
        self.assertEqual(features["target_end_rank"], 1.0)
        self.assertGreater(
            features["candidate_30_motion_alignment"],
            features["candidate_31_motion_alignment"],
        )
        self.assertGreater(features["candidate_30_progress_m"], 0.9)

    def test_candidate_choice_features_do_not_include_intended_goal(self):
        candidates = [
            {"candidate_id": "30", "position": {"x": 1.0, "y": 0.0}},
            {"candidate_id": "31", "position": {"x": 0.0, "y": 1.0}},
        ]
        features = candidate_choice_feature_dict(
            candidates,
            "30",
            history=self.history,
            prompt_style="realtime_motion",
        )
        self.assertNotIn("target_candidate_id", features)
        self.assertNotIn("target_object_name", features)
        self.assertEqual(features["choice_candidate_id"], "30")

    def test_conditional_choice_learns_closer_candidate_preference(self):
        matrices = [
            np.array([[0.1], [1.0]]),
            np.array([[1.0], [0.1]]),
        ] * 10
        selected = [0, 1] * 10
        coefficients, _loss = fit_conditional_choice(matrices, selected, l2=0.1)
        self.assertLess(coefficients[0], 0.0)
        probabilities = choice_probabilities(np.array([[0.1], [1.0]]), coefficients)
        self.assertGreater(probabilities[0], probabilities[1])

    def test_pairwise_choice_learns_winner_margin(self):
        matrices = [
            np.array([[0.1], [1.0]]),
            np.array([[1.0], [0.1]]),
        ] * 10
        selected = [0, 1] * 10
        coefficients, _loss = fit_pairwise_choice(matrices, selected, l2=0.1)
        self.assertLess(coefficients[0], 0.0)
        utilities = np.array([[0.1], [1.0]]).dot(coefficients)
        self.assertGreater(utilities[0] - utilities[1], 0.0)

    def test_layout_ranking_validation_reports_layout_level_metrics(self):
        matrices = []
        candidate_ids = []
        selected = []
        targets = []
        groups = []
        for layout_index in range(4):
            for example_index in range(6):
                matrices.append(np.array([[0.0], [1.0]]))
                candidate_ids.append(["30", "31"])
                targets.append("30")
                selected.append(0 if example_index < layout_index + 2 else 1)
                groups.append("layout{}".format(layout_index))
        metrics = grouped_layout_ranking_validation(
            matrices,
            candidate_ids,
            selected,
            np.asarray(targets),
            np.asarray(groups),
            l2=1.0,
        )
        self.assertEqual(len(metrics["layouts"]), 4)
        self.assertEqual(metrics["comparable_layout_pairs"], 6)
        self.assertIn("spearman_rank_correlation", metrics)

    def test_motion_progress_indices_use_cumulative_distance(self):
        history = [
            {"ee_position": {"x": 0.0, "y": 0.0}},
            {"ee_position": {"x": 0.1, "y": 0.0}},
            {"ee_position": {"x": 0.4, "y": 0.0}},
            {"ee_position": {"x": 1.0, "y": 0.0}},
        ]
        self.assertEqual(
            motion_progress_indices(history, [0.15, 0.30, 0.45, 0.60]),
            [1, 2],
        )

    def test_early_response_metrics_penalize_dominance_and_probability_drop(self):
        episodes = [
            {"target_candidate_id": "30", "correct_probabilities": [0.2, 0.6, 0.4]},
            {"target_candidate_id": "31", "correct_probabilities": [0.1, 0.2, 0.3]},
        ]
        candidate_rows = [
            {"30": 0.8, "31": 0.2},
            {"30": 0.9, "31": 0.1},
        ]
        metrics = early_response_metrics(episodes, candidate_rows, ["30", "31"])
        self.assertAlmostEqual(metrics["surrogate_macro_correct_probability"], 0.3)
        self.assertAlmostEqual(metrics["surrogate_worst_target_correct_probability"], 0.2)
        self.assertAlmostEqual(metrics["surrogate_progress_nonmonotonicity"], 0.05)
        self.assertAlmostEqual(metrics["surrogate_prediction_dominance"], 0.85)
        self.assertAlmostEqual(metrics["surrogate_prediction_dominance_excess"], 0.35)

    def test_ood_constraint_uses_exceedance_rate(self):
        package = {
            "ood_detector": {
                "scaler": IdentityScaler(),
                "model": SquaredDistanceModel(),
                "threshold": 2.0,
            }
        }
        args = SimpleNamespace(
            disable_ood_constraint=False,
            ood_threshold=0.0,
            max_ood_exceedance_rate=0.25,
            ood_reference_exceedance_tolerance=0.02,
            ood_reference_distance_ratio=1.05,
        )
        metrics = ood_metrics(package, np.array([[1.0, 0.0], [3.0, 0.0]]), args)
        self.assertAlmostEqual(metrics["ood_exceedance_rate"], 0.5)
        self.assertFalse(metrics["ood_constraint_passed"])
        self.assertGreater(metrics["ood_tail_penalty"], 0.0)

    def test_primitive_selection_balances_source_targets(self):
        primitives = [
            {"target_candidate_id": "30", "value": index}
            for index in range(4)
        ] + [
            {"target_candidate_id": "31", "value": index}
            for index in range(2)
        ]
        selected = select_balanced_primitives(primitives, 4)
        self.assertEqual([item["target_candidate_id"] for item in selected], ["30", "31", "30", "31"])

    def test_primitives_by_target_does_not_cross_target_trajectories(self):
        primitives = [
            {"primitive_id": "30-a", "target_candidate_id": "30"},
            {"primitive_id": "30-b", "target_candidate_id": "30"},
            {"primitive_id": "31-a", "target_candidate_id": "31"},
        ]
        grouped = primitives_by_target(primitives, 1)
        self.assertEqual([item["primitive_id"] for item in grouped["30"]], ["30-a"])
        self.assertEqual([item["primitive_id"] for item in grouped["31"]], ["31-a"])

    def test_surrogate_keeps_semantic_abstention_but_drops_api_failure(self):
        self.assertFalse(is_system_prediction_failure({
            "prediction_failed": True,
            "reason": "no_intent: Multiple targets fit motion.",
        }))
        self.assertTrue(is_system_prediction_failure({
            "prediction_failed": True,
            "reason": "prediction_failed: Error code: 401 invalid_api_key",
        }))

    def test_ood_scaler_applies_variance_floor(self):
        matrix = np.array([[1.0, 0.0], [1.001, 1.0], [0.999, 0.0]])
        scaler = fit_ood_scaler(matrix, 0.01)
        self.assertGreaterEqual(float(np.min(scaler.scale_)), 0.01)
        self.assertTrue(is_system_prediction_failure({
            "predicted_candidate_id": "",
            "raw_predictions": [{"reason": "prediction_failed: Connection error."}],
        }))


if __name__ == "__main__":
    unittest.main()
