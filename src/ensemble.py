"""Правила объединения готовых моделей без дообучения.

Вход: оценки нескольких чекпойнтов формы [модели, снимки, классы].
Выход: совместные вероятности и/или бинарные решения по 14 патологиям.

Основные правила: среднее вероятностей, голосование k из M (в т.ч. поклассовое),
классовые эксперты, экспертный каскад, logistic stacking на val.
Пороги и параметры подбираются снаружи (обычно на val), здесь только арифметика.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def binary_votes(
    model_scores: np.ndarray, model_thresholds: np.ndarray
) -> np.ndarray:
    """Преобразует оценки моделей в голоса формы [модели, снимки, классы]."""
    scores = np.asarray(model_scores, dtype=float)
    thresholds = np.asarray(model_thresholds, dtype=float)
    if scores.ndim != 3:
        raise ValueError("model_scores должен иметь форму [модели, снимки, классы].")
    if thresholds.shape != (scores.shape[0], scores.shape[2]):
        raise ValueError("model_thresholds должен иметь форму [модели, классы].")
    return (scores >= thresholds[:, None, :]).astype(np.int8)


def majority_vote(
    model_scores: np.ndarray,
    model_thresholds: np.ndarray,
    min_votes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает долю голосов и порог для правила `min_votes из M`."""
    votes = binary_votes(model_scores, model_thresholds)
    n_models = votes.shape[0]
    if not 1 <= min_votes <= n_models:
        raise ValueError("min_votes должен находиться в диапазоне от 1 до M.")
    score = votes.mean(axis=0, dtype=float)
    thresholds = np.full(votes.shape[2], min_votes / n_models, dtype=float)
    return score, thresholds


def tune_vote_counts(y_true: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """Выбирает на валидации отдельное правило `k из M` для каждого класса."""
    y = np.asarray(y_true, dtype=int)
    votes = np.asarray(votes, dtype=int)
    if votes.ndim != 3 or y.shape != votes.shape[1:]:
        raise ValueError("Несовместимые формы y_true и votes.")

    counts = votes.sum(axis=0)
    n_models, _, n_classes = votes.shape
    selected = np.ones(n_classes, dtype=int)
    for class_idx in range(n_classes):
        best_f1 = -1.0
        best_k = 1
        for k in range(1, n_models + 1):
            pred = (counts[:, class_idx] >= k).astype(int)
            value = f1_score(y[:, class_idx], pred, zero_division=0)
            if value > best_f1 + 1e-12 or (
                abs(value - best_f1) <= 1e-12 and k > best_k
            ):
                best_f1 = value
                best_k = k
        selected[class_idx] = best_k
    return selected


def apply_tuned_vote(
    votes: np.ndarray, vote_counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Применяет заранее выбранные поклассовые значения `k`."""
    votes = np.asarray(votes, dtype=int)
    k = np.asarray(vote_counts, dtype=int)
    if votes.ndim != 3 or k.shape != (votes.shape[2],):
        raise ValueError("Несовместимые формы votes и vote_counts.")
    if np.any(k < 1) or np.any(k > votes.shape[0]):
        raise ValueError("Каждое значение k должно находиться в диапазоне от 1 до M.")
    return votes.mean(axis=0, dtype=float), k / votes.shape[0]


def select_class_experts(
    y_true: np.ndarray,
    model_scores: np.ndarray,
    min_positives: int = 10,
    fallback_model: int = 0,
) -> np.ndarray:
    """Выбирает лучшую по val-AUROC модель отдельно для каждого класса."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(model_scores, dtype=float)
    if scores.ndim != 3 or y.shape != scores.shape[1:]:
        raise ValueError("Несовместимые формы y_true и model_scores.")
    if not 0 <= fallback_model < scores.shape[0]:
        raise ValueError("Некорректный индекс fallback_model.")

    experts = np.full(scores.shape[2], fallback_model, dtype=int)
    for class_idx in range(scores.shape[2]):
        positives = int(y[:, class_idx].sum())
        negatives = len(y) - positives
        if positives < min_positives or negatives < min_positives:
            continue
        values = [
            roc_auc_score(y[:, class_idx], scores[model_idx, :, class_idx])
            for model_idx in range(scores.shape[0])
        ]
        experts[class_idx] = int(np.argmax(values))
    return experts


def combine_class_experts(
    model_scores: np.ndarray, expert_indices: np.ndarray
) -> np.ndarray:
    """Собирает 14 выходов из поклассово выбранных моделей."""
    scores = np.asarray(model_scores, dtype=float)
    experts = np.asarray(expert_indices, dtype=int)
    if scores.ndim != 3 or experts.shape != (scores.shape[2],):
        raise ValueError("Несовместимые формы model_scores и expert_indices.")
    if np.any(experts < 0) or np.any(experts >= scores.shape[0]):
        raise ValueError("Индекс эксперта выходит за границы списка моделей.")
    return np.column_stack(
        [scores[experts[class_idx], :, class_idx] for class_idx in range(scores.shape[2])]
    )


def class_expert_thresholds(
    model_thresholds: np.ndarray, expert_indices: np.ndarray
) -> np.ndarray:
    """Берёт для каждого класса порог выбранной модели-эксперта."""
    thresholds = np.asarray(model_thresholds, dtype=float)
    experts = np.asarray(expert_indices, dtype=int)
    if thresholds.ndim != 2 or experts.shape != (thresholds.shape[1],):
        raise ValueError("Несовместимые формы model_thresholds и expert_indices.")
    return np.array(
        [thresholds[experts[i], i] for i in range(thresholds.shape[1])], dtype=float
    )


def expert_cascade(
    model_scores: np.ndarray,
    model_thresholds: np.ndarray,
    expert_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Передаёт спорные решения поклассовому эксперту.

    Согласие всех моделей или всех, кроме одной, считается достаточным.
    Остальные случаи, включая ничью в чётном ансамбле, решает эксперт.
    """
    scores = np.asarray(model_scores, dtype=float)
    votes = binary_votes(scores, model_thresholds)
    if votes.shape[0] < 3:
        raise ValueError("Для экспертного каскада нужны минимум три модели.")
    counts = votes.sum(axis=0)
    expert_score = combine_class_experts(scores, expert_indices)
    output = expert_score.copy()
    output[counts <= 1] = 0.0
    output[counts >= votes.shape[0] - 1] = 1.0
    thresholds = class_expert_thresholds(model_thresholds, expert_indices)
    return output, thresholds


def _to_logits(scores: np.ndarray) -> np.ndarray:
    # Логиты используются как признаки для логистического стекинга.
    clipped = np.clip(scores, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def _best_binary_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Порог с максимальным F1 на одном классе (сетка 0.05…0.95)."""
    best_f1 = -1.0
    best_threshold = 0.5
    for threshold in np.linspace(0.05, 0.95, 19):
        value = f1_score(
            y_true, (y_score >= threshold).astype(int), zero_division=0
        )
        if value > best_f1 + 1e-12:
            best_f1 = value
            best_threshold = float(threshold)
    return best_threshold


@dataclass(frozen=True)
class StackingResult:
    """OOF-оценки на val и независимые оценки на test."""

    val_score: np.ndarray
    test_score: np.ndarray
    thresholds: np.ndarray
    fallback_classes: np.ndarray


def fit_predict_stacking(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    fallback_experts: np.ndarray,
    model_thresholds: np.ndarray,
    min_positives: int = 10,
    seed: int = 42,
) -> StackingResult:
    """Строит поклассовый logistic stacking только на валидационных данных."""
    y = np.asarray(y_val, dtype=int)
    val_scores = np.asarray(val_scores, dtype=float)
    test_scores = np.asarray(test_scores, dtype=float)
    if val_scores.ndim != 3 or test_scores.ndim != 3:
        raise ValueError("Оценки должны иметь форму [модели, снимки, классы].")
    if val_scores.shape[0] != test_scores.shape[0] or val_scores.shape[2] != test_scores.shape[2]:
        raise ValueError("Val и test должны иметь одинаковые модели и классы.")
    if y.shape != val_scores.shape[1:]:
        raise ValueError("Несовместимые формы y_val и val_scores.")

    expert_val = combine_class_experts(val_scores, fallback_experts)
    expert_test = combine_class_experts(test_scores, fallback_experts)
    thresholds = class_expert_thresholds(model_thresholds, fallback_experts)
    val_output = expert_val.copy()
    test_output = expert_test.copy()
    fallback_mask = np.zeros(val_scores.shape[2], dtype=bool)

    for class_idx in range(val_scores.shape[2]):
        target = y[:, class_idx]
        positives = int(target.sum())
        negatives = len(target) - positives
        if positives < min_positives or negatives < min_positives:
            fallback_mask[class_idx] = True
            continue

        x_val = _to_logits(val_scores[:, :, class_idx].T)
        x_test = _to_logits(test_scores[:, :, class_idx].T)
        n_splits = min(5, positives, negatives)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(target), dtype=float)

        for train_idx, holdout_idx in splitter.split(x_val, target):
            model = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            )
            model.fit(x_val[train_idx], target[train_idx])
            oof[holdout_idx] = model.predict_proba(x_val[holdout_idx])[:, 1]

        final_model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        final_model.fit(x_val, target)
        val_output[:, class_idx] = oof
        test_output[:, class_idx] = final_model.predict_proba(x_test)[:, 1]
        thresholds[class_idx] = _best_binary_threshold(target, oof)

    return StackingResult(
        val_score=val_output,
        test_score=test_output,
        thresholds=thresholds,
        fallback_classes=fallback_mask,
    )


def pairwise_disagreement(votes: np.ndarray) -> np.ndarray:
    """Доля несовпадающих бинарных решений для каждой пары моделей."""
    votes = np.asarray(votes, dtype=int)
    if votes.ndim != 3:
        raise ValueError("votes должен иметь форму [модели, снимки, классы].")
    matrix = np.zeros((votes.shape[0], votes.shape[0]), dtype=float)
    for i in range(votes.shape[0]):
        for j in range(i + 1, votes.shape[0]):
            value = float(np.mean(votes[i] != votes[j]))
            matrix[i, j] = value
            matrix[j, i] = value
    return matrix


def consensus_summary(y_true: np.ndarray, votes: np.ndarray) -> list[dict[str, float]]:
    """Точность строгого большинства при разных уровнях согласия."""
    y = np.asarray(y_true, dtype=int)
    votes = np.asarray(votes, dtype=int)
    if votes.ndim != 3 or y.shape != votes.shape[1:]:
        raise ValueError("Несовместимые формы y_true и votes.")
    counts = votes.sum(axis=0)
    strength = np.maximum(counts, votes.shape[0] - counts)
    majority = (counts >= (votes.shape[0] // 2 + 1)).astype(int)
    rows: list[dict[str, float]] = []
    first_level = votes.shape[0] // 2 if votes.shape[0] % 2 == 0 else votes.shape[0] // 2 + 1
    for level in range(first_level, votes.shape[0] + 1):
        mask = strength == level
        negative_decisions = mask & (majority == 0)
        positive_decisions = mask & (majority == 1)
        rows.append(
            {
                "agreement": level,
                "count": int(mask.sum()),
                "accuracy": float(np.mean(majority[mask] == y[mask])) if mask.any() else float("nan"),
                "tie": bool(votes.shape[0] % 2 == 0 and level == votes.shape[0] // 2),
                "negative_decisions": int(negative_decisions.sum()),
                "positive_decisions": int(positive_decisions.sum()),
            }
        )
    return rows


def unique_correct_counts(y_true: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """Число решений, где только одна конкретная модель оказалась права."""
    y = np.asarray(y_true, dtype=int)
    votes = np.asarray(votes, dtype=int)
    correct = votes == y[None, :, :]
    return np.array(
        [int(np.sum(correct[i] & (correct.sum(axis=0) == 1))) for i in range(votes.shape[0])],
        dtype=int,
    )
