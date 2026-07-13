"""Метрики для multi-label задачи: AUROC, PR-AUC, F1/sens/spec, bootstrap-CI.

Все функции устойчивы к вырожденным случаям (класс без положительных или без
отрицательных примеров в подвыборке → AUROC не определён, возвращается NaN и
исключается из усреднения).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.constants import PATHOLOGIES


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUROC для одного класса; NaN если только один класс присутствует."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def per_class_auroc(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """AUROC по каждому из 14 классов."""
    return {
        cls: _safe_auroc(y_true[:, i], y_score[:, i])
        for i, cls in enumerate(PATHOLOGIES)
    }


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Среднее AUROC по классам (NaN-классы исключаются)."""
    vals = list(per_class_auroc(y_true, y_score).values())
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def micro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Micro-AUROC по всем меткам сразу; NaN если метрика не определена."""
    if len(np.unique(y_true.ravel())) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score, average="micro"))


def per_class_ap(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """PR-AUC (average precision) по каждому классу."""
    result = {}
    for i, cls in enumerate(PATHOLOGIES):
        if y_true[:, i].sum() == 0:
            result[cls] = float("nan")
        else:
            result[cls] = float(average_precision_score(y_true[:, i], y_score[:, i]))
    return result


def macro_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Среднее PR-AUC по классам (NaN-классы исключаются)."""
    vals = [v for v in per_class_ap(y_true, y_score).values() if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def micro_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Micro PR-AUC (average precision) по всем меткам сразу."""
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score, average="micro"))


def tune_thresholds(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """Подбирает пороги по классам, максимизируя F1 (на валидации)."""
    thresholds = np.full(len(PATHOLOGIES), 0.5, dtype=np.float32)
    grid = np.linspace(0.05, 0.95, 19)
    for i in range(len(PATHOLOGIES)):
        if len(np.unique(y_true[:, i])) < 2:
            continue
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f1 = f1_score(y_true[:, i], (y_score[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[i] = best_t
    return thresholds


def classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray
) -> dict[str, dict[str, float]]:
    """Precision/recall/F1/specificity по классам при заданных порогах."""
    out: dict[str, dict[str, float]] = {}
    for i, cls in enumerate(PATHOLOGIES):
        y = y_true[:, i]
        pred = (y_score[:, i] >= thresholds[i]).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        f1 = f1_score(y, pred, zero_division=0)
        out[cls] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "sensitivity": sens,
            "specificity": spec,
            "support": int(y.sum()),
            "predicted_positive": int(pred.sum()),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
    return out


def per_class_confusion(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray
) -> dict[str, dict[str, int]]:
    """Матрица ошибок 2×2 для каждого класса multi-label задачи."""
    y_pred = (y_score >= thresholds.reshape(1, -1)).astype(int)
    result: dict[str, dict[str, int]] = {}
    for i, cls in enumerate(PATHOLOGIES):
        y = y_true[:, i]
        pred = y_pred[:, i]
        result[cls] = {
            "tp": int(((pred == 1) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()),
            "tn": int(((pred == 0) & (y == 0)).sum()),
            "fn": int(((pred == 0) & (y == 1)).sum()),
        }
    return result


def multilabel_summary_metrics(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray
) -> dict[str, float]:
    """Сводные метрики для multi-label классификации.

    `exact_match_accuracy` — доля снимков, где весь 14-мерный вектор предсказан
    верно. `label_accuracy` — средняя точность по отдельным бинарным меткам.
    Для несбалансированного датасета основные метрики — macro/micro F1 и AUC.
    """
    y_pred = (y_score >= thresholds.reshape(1, -1)).astype(int)
    return {
        "exact_match_accuracy": float(accuracy_score(y_true, y_pred)),
        "label_accuracy": float((y_true == y_pred).mean()),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_micro": float(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_micro": float(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "auroc_macro": macro_auroc(y_true, y_score),
        "auroc_micro": micro_auroc(y_true, y_score),
        "pr_auc_macro": macro_ap(y_true, y_score),
        "pr_auc_micro": micro_ap(y_true, y_score),
    }


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Бутстрэп-CI для macro-AUROC и per-class AUROC.

    Возвращает:
        dict со значениями (точечная оценка, нижняя граница CI, верхняя граница CI)
        для 'macro' и каждого класса.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    macro_samples: list[float] = []
    class_samples: dict[str, list[float]] = {c: [] for c in PATHOLOGIES}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, ys = y_true[idx], y_score[idx]
        macro_samples.append(macro_auroc(yt, ys))
        for cls, v in per_class_auroc(yt, ys).items():
            class_samples[cls].append(v)

    def ci(samples: list[float], point: float) -> tuple[float, float, float]:
        arr = np.array([s for s in samples if not np.isnan(s)])
        if len(arr) == 0:
            return (point, float("nan"), float("nan"))
        low = float(np.percentile(arr, 100 * alpha / 2))
        high = float(np.percentile(arr, 100 * (1 - alpha / 2)))
        return (point, low, high)

    result: dict[str, tuple[float, float, float]] = {}
    result["macro"] = ci(macro_samples, macro_auroc(y_true, y_score))
    pc = per_class_auroc(y_true, y_score)
    for cls in PATHOLOGIES:
        result[cls] = ci(class_samples[cls], pc[cls])
    return result


def bootstrap_delta_ci(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """CI для разницы macro-AUROC (модель A − модель B) на парном бутстрэпе.

    Возвращает:
        (точечная разница, нижняя граница CI, верхняя граница CI, p_value_like),
        где p_value_like — доля бутстрэп-сэмплов, где A не превзошла B
        (грубая оценка значимости).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        d = macro_auroc(yt, score_a[idx]) - macro_auroc(yt, score_b[idx])
        if not np.isnan(d):
            deltas.append(d)
    arr = np.array(deltas)
    point = macro_auroc(y_true, score_a) - macro_auroc(y_true, score_b)
    low = float(np.percentile(arr, 100 * alpha / 2))
    high = float(np.percentile(arr, 100 * (1 - alpha / 2)))
    p_like = float((arr <= 0).mean())
    return (point, low, high, p_like)
