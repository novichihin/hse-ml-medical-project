"""Проверки правил голосования и экспертов из src.ensemble."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.ensemble import (
    apply_tuned_vote,
    combine_class_experts,
    consensus_summary,
    expert_cascade,
    majority_vote,
    select_class_experts,
    tune_vote_counts,
)
from src.run_ensemble_study import (
    DEFAULT_CHECKPOINTS,
    CachedPrediction,
    _stack_predictions,
    build_methods,
)


class EnsembleTest(unittest.TestCase):
    def test_default_ensemble_uses_six_candidates(self) -> None:
        self.assertEqual(
            DEFAULT_CHECKPOINTS,
            [
                "models/improved_densenet169.pt",
                "models/baseline_densenet121.pt",
                "models/improved_effnetv2_s.pt",
                "models/modern_mambaout_femto.pt",
                "models/modern_rapidnet_ti.pt",
                "models/modern_pe_core_tiny.pt",
            ],
        )

    def test_prediction_order_must_match(self) -> None:
        common = {
            "checkpoint": Path("model.pt"),
            "name": "model",
            "arch": "densenet121",
            "image_size": 224,
            "y_true": np.zeros((2, 1)),
            "y_score": np.zeros((2, 1)),
            "thresholds": np.full(1, 0.5),
            "tta": False,
        }
        first = CachedPrediction(
            **common,
            image_index=np.array(["a.png", "b.png"]),
        )
        second = CachedPrediction(
            **common,
            image_index=np.array(["b.png", "a.png"]),
        )
        with self.assertRaisesRegex(ValueError, "порядок снимков"):
            _stack_predictions([first, second])

    def test_six_candidates_build_all_requested_methods(self) -> None:
        sample_count = 28
        class_count = 14
        y_true = np.fromfunction(
            lambda row, column: (row + column) % 4 == 0,
            (sample_count, class_count),
        ).astype(int)
        image_index = np.array([f"image_{idx}.png" for idx in range(sample_count)])
        val_predictions = []
        test_predictions = []
        for model_idx in range(6):
            quality = 0.42 - model_idx * 0.04
            score = np.clip(
                0.5 + (y_true * 2 - 1) * quality,
                0.01,
                0.99,
            )
            common = {
                "checkpoint": Path(f"model_{model_idx}.pt"),
                "name": f"model_{model_idx}",
                "arch": "densenet121",
                "image_size": 224,
                "y_true": y_true,
                "y_score": score,
                "thresholds": np.full(class_count, 0.5),
                "image_index": image_index,
                "tta": False,
            }
            val_predictions.append(CachedPrediction(**common))
            test_predictions.append(CachedPrediction(**common))

        methods, context = build_methods(val_predictions, test_predictions)
        names = {method.name for method in methods}

        self.assertTrue(
            {
                "mean_probability_6",
                "majority_4_of_6",
                "majority_3_of_5",
                "majority_2_of_3",
                "classwise_k_of_6",
                "class_experts",
                "expert_cascade",
                "logistic_stacking",
            }.issubset(names)
        )
        self.assertEqual(len(context["top3"]), 3)
        self.assertEqual(len(context["top5"]), 5)

    def test_majority_two_of_three(self) -> None:
        scores = np.array(
            [
                [[0.9], [0.1]],
                [[0.8], [0.7]],
                [[0.2], [0.6]],
            ]
        )
        thresholds = np.full((3, 1), 0.5)
        vote_score, vote_threshold = majority_vote(scores, thresholds, min_votes=2)
        np.testing.assert_allclose(vote_score[:, 0], [2 / 3, 2 / 3])
        np.testing.assert_allclose(vote_threshold, [2 / 3])

    def test_majority_three_of_five(self) -> None:
        scores = np.array([[[0.9]], [[0.8]], [[0.7]], [[0.2]], [[0.1]]])
        thresholds = np.full((5, 1), 0.5)
        vote_score, vote_threshold = majority_vote(scores, thresholds, min_votes=3)
        np.testing.assert_allclose(vote_score, [[0.6]])
        np.testing.assert_allclose(vote_threshold, [0.6])

    def test_majority_four_of_six(self) -> None:
        scores = np.array(
            [[[0.9]], [[0.8]], [[0.7]], [[0.6]], [[0.2]], [[0.1]]]
        )
        thresholds = np.full((6, 1), 0.5)
        vote_score, vote_threshold = majority_vote(scores, thresholds, min_votes=4)
        np.testing.assert_allclose(vote_score, [[4 / 6]])
        np.testing.assert_allclose(vote_threshold, [4 / 6])

    def test_six_model_consensus_includes_tie(self) -> None:
        y_true = np.array([[0], [1]])
        votes = np.array(
            [
                [[1], [1]],
                [[1], [1]],
                [[1], [1]],
                [[0], [1]],
                [[0], [0]],
                [[0], [0]],
            ]
        )
        rows = consensus_summary(y_true, votes)
        self.assertEqual(rows[0]["agreement"], 3)
        self.assertTrue(rows[0]["tie"])
        self.assertEqual(rows[0]["negative_decisions"], 1)
        self.assertEqual(rows[0]["positive_decisions"], 0)
        self.assertEqual(rows[1]["agreement"], 4)
        self.assertEqual(rows[1]["positive_decisions"], 1)

    def test_tuned_vote_selects_class_specific_k(self) -> None:
        y_true = np.array([[1, 1], [1, 0], [0, 0], [0, 0]])
        votes = np.array(
            [
                [[1, 1], [1, 1], [1, 0], [0, 0]],
                [[1, 0], [1, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 0], [0, 0], [0, 0]],
            ]
        )
        selected = tune_vote_counts(y_true, votes)
        np.testing.assert_array_equal(selected, [2, 1])
        score, thresholds = apply_tuned_vote(votes, selected)
        np.testing.assert_allclose(score.shape, y_true.shape)
        np.testing.assert_allclose(thresholds, [2 / 3, 1 / 3])

    def test_class_experts_are_selected_per_class(self) -> None:
        y_true = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        scores = np.array(
            [
                [[0.1, 0.4], [0.2, 0.3], [0.8, 0.7], [0.9, 0.6]],
                [[0.4, 0.1], [0.3, 0.9], [0.7, 0.2], [0.6, 0.8]],
            ]
        )
        experts = select_class_experts(
            y_true, scores, min_positives=1, fallback_model=0
        )
        np.testing.assert_array_equal(experts, [0, 1])
        combined = combine_class_experts(scores, experts)
        np.testing.assert_allclose(combined[:, 0], scores[0, :, 0])
        np.testing.assert_allclose(combined[:, 1], scores[1, :, 1])

    def test_expert_cascade_uses_consensus_and_expert_for_disagreement(self) -> None:
        scores = np.array(
            [
                [[0.9], [0.9], [0.9]],
                [[0.9], [0.9], [0.1]],
                [[0.9], [0.1], [0.1]],
                [[0.9], [0.1], [0.1]],
                [[0.1], [0.1], [0.1]],
            ]
        )
        thresholds = np.full((5, 1), 0.5)
        cascade_score, cascade_threshold = expert_cascade(
            scores, thresholds, np.array([0])
        )
        np.testing.assert_allclose(cascade_score[:, 0], [1.0, 0.9, 0.0])
        np.testing.assert_allclose(cascade_threshold, [0.5])

    def test_expert_cascade_resolves_three_of_six_tie(self) -> None:
        scores = np.array(
            [[[0.9]], [[0.9]], [[0.9]], [[0.1]], [[0.1]], [[0.1]]]
        )
        thresholds = np.full((6, 1), 0.5)
        cascade_score, _ = expert_cascade(scores, thresholds, np.array([0]))
        np.testing.assert_allclose(cascade_score, [[0.9]])


if __name__ == "__main__":
    unittest.main()
