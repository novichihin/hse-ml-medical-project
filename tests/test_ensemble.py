"""Проверки правил голосования и экспертов из src.ensemble."""

from __future__ import annotations

import unittest

import numpy as np

from src.ensemble import (
    apply_tuned_vote,
    combine_class_experts,
    expert_cascade,
    majority_vote,
    select_class_experts,
    tune_vote_counts,
)


class EnsembleTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
