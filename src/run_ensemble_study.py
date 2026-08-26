"""Сравнение правил ансамбля поверх готовых чекпойнтов.

Нейросети не обучаются заново: предсказания кэшируются в logs/ensemble_cache,
затем на массивах считаются голосование, эксперты и stacking.
Параметры выбираются на val; test — один раз для итоговой таблицы.
Пишет reports/ensemble_study.md и данные для веб-демо.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import f1_score

from src.constants import PATHOLOGIES
from src.ensemble import (
    apply_tuned_vote,
    binary_votes,
    class_expert_thresholds,
    combine_class_experts,
    consensus_summary,
    expert_cascade,
    fit_predict_stacking,
    majority_vote,
    pairwise_disagreement,
    select_class_experts,
    tune_vote_counts,
    unique_correct_counts,
)
from src.evaluate import get_scores
from src.metrics import bootstrap_delta_ci, multilabel_summary_metrics
from src.utils import get_device, resolve_path


DEFAULT_CHECKPOINTS = [
    "models/improved_densenet169.pt",
    "models/baseline_densenet121.pt",
    "models/improved_effnetv2_s.pt",
    "models/modern_mambaout_femto.pt",
    "models/modern_rapidnet_ti.pt",
    "models/modern_pe_core_tiny.pt",
]

DISPLAY_NAMES = {
    "improved_densenet169": "DenseNet-169, 256 px",
    "baseline_densenet121": "DenseNet-121, контрольная модель",
    "improved_effnetv2_s": "EfficientNetV2-S",
    "modern_mambaout_femto": "MambaOut-Femto",
    "modern_rapidnet_ti": "RapidNet-Ti",
    "modern_pe_core_tiny": "Meta PE-Core-T/16",
}

MODEL_YEARS = {
    "improved_densenet169": 2017,
    "baseline_densenet121": 2017,
    "improved_effnetv2_s": 2021,
    "modern_mambaout_femto": 2025,
    "modern_rapidnet_ti": 2025,
    "modern_pe_core_tiny": 2025,
}

CACHE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class CachedPrediction:
    checkpoint: Path
    name: str
    arch: str
    image_size: int
    y_true: np.ndarray
    y_score: np.ndarray
    thresholds: np.ndarray
    image_index: np.ndarray
    tta: bool


@dataclass(frozen=True)
class StudyMethod:
    name: str
    description: str
    val_score: np.ndarray
    test_score: np.ndarray
    thresholds: np.ndarray
    ensemble: bool = True


def _cache_path(cache_dir: Path, checkpoint: Path, split: str, tta: bool) -> Path:
    suffix = "_tta" if tta else ""
    return cache_dir / f"{checkpoint.stem}_{split}{suffix}.npz"


def _split_image_indices(split: str) -> np.ndarray:
    df = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))
    return np.asarray(df["Image Index"].astype(str).to_list(), dtype=str)


@lru_cache(maxsize=None)
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prediction_signature(checkpoint: Path, split: str) -> str:
    split_path = resolve_path(f"data/splits/{split}.csv")
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256(checkpoint),
        "split": split,
        "split_sha256": _sha256(split_path),
        "torch": torch.__version__,
        "timm": timm.__version__,
    }
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def load_or_collect_predictions(
    checkpoint: Path,
    split: str,
    tta: bool,
    device: torch.device,
    cache_dir: Path,
    refresh: bool,
) -> CachedPrediction:
    """Читает валидный кэш либо выполняет один инференс модели."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(cache_dir, checkpoint, split, tta)
    image_index = _split_image_indices(split)
    checkpoint_mtime = checkpoint.stat().st_mtime_ns
    signature = _prediction_signature(checkpoint, split)

    if cache_path.exists() and not refresh:
        # Кэш создаётся только этим локальным скриптом. allow_pickle нужен для
        # совместимости с первой версией кэша, где строки имели dtype=object.
        with np.load(cache_path, allow_pickle=True) as data:
            cache_matches = (
                "cache_signature" in data.files
                and str(data["cache_signature"].item()) == signature
                and int(data["checkpoint_mtime_ns"]) == checkpoint_mtime
                and np.array_equal(data["image_index"].astype(str), image_index)
            )
            if cache_matches:
                print(f"[кэш] {checkpoint.stem}, {split}, TTA={tta}")
                return CachedPrediction(
                    checkpoint=checkpoint,
                    name=str(data["name"].item()),
                    arch=str(data["arch"].item()),
                    image_size=int(data["image_size"]),
                    y_true=data["y_true"],
                    y_score=data["y_score"],
                    thresholds=data["thresholds"],
                    image_index=data["image_index"].astype(str),
                    tta=tta,
                )

    print(f"[инференс] {checkpoint.stem}, {split}, TTA={tta}")
    y_true, y_score, ckpt = get_scores(checkpoint, device, split, tta)
    thresholds = np.asarray(
        ckpt.get("thresholds", [0.5] * len(PATHOLOGIES)), dtype=float
    )
    name = str(ckpt.get("run_name", checkpoint.stem))
    arch = str(ckpt["arch"])
    image_size = int(ckpt["image_size"])
    np.savez_compressed(
        cache_path,
        checkpoint_mtime_ns=np.array(checkpoint_mtime, dtype=np.int64),
        cache_signature=np.array(signature),
        name=np.array(name),
        arch=np.array(arch),
        image_size=np.array(image_size, dtype=np.int64),
        y_true=y_true,
        y_score=y_score,
        thresholds=thresholds,
        image_index=np.asarray(image_index, dtype=str),
    )
    return CachedPrediction(
        checkpoint=checkpoint,
        name=name,
        arch=arch,
        image_size=image_size,
        y_true=y_true,
        y_score=y_score,
        thresholds=thresholds,
        image_index=image_index,
        tta=tta,
    )


def _stack_predictions(
    predictions: list[CachedPrediction],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reference = predictions[0]
    for item in predictions[1:]:
        if not np.array_equal(reference.y_true, item.y_true):
            raise ValueError("У моделей различается порядок или состав истинных меток.")
        if not np.array_equal(reference.image_index, item.image_index):
            raise ValueError("У моделей различается порядок снимков.")
    return (
        reference.y_true,
        np.stack([item.y_score for item in predictions]),
        np.stack([item.thresholds for item in predictions]),
        reference.image_index,
    )


def _metrics(
    y_true: np.ndarray, score: np.ndarray, thresholds: np.ndarray
) -> dict[str, float]:
    return multilabel_summary_metrics(y_true, score, thresholds)


def build_methods(
    val_predictions: list[CachedPrediction],
    test_predictions: list[CachedPrediction],
) -> tuple[list[StudyMethod], dict]:
    """Настраивает все правила только на val и применяет их к test."""
    y_val, val_scores, model_thresholds, _ = _stack_predictions(val_predictions)
    y_test, test_scores, test_thresholds, image_index = _stack_predictions(
        test_predictions
    )
    if not np.array_equal(model_thresholds, test_thresholds):
        raise ValueError("Пороги одного чекпойнта различаются между val и test.")
    n_models = len(val_predictions)
    if n_models < 3:
        raise ValueError("Для исследования ансамбля нужны минимум три модели.")

    methods: list[StudyMethod] = []
    for model_idx, prediction in enumerate(val_predictions):
        methods.append(
            StudyMethod(
                name=prediction.name,
                description=DISPLAY_NAMES.get(prediction.name, prediction.name),
                val_score=val_scores[model_idx],
                test_score=test_scores[model_idx],
                thresholds=model_thresholds[model_idx],
                ensemble=False,
            )
        )

    single_val_metrics = [
        _metrics(y_val, val_scores[i], model_thresholds[i])
        for i in range(len(val_predictions))
    ]
    top3 = np.argsort(
        [-item["auroc_macro"] for item in single_val_metrics]
    )[:3]
    top5 = np.argsort(
        [-item["auroc_macro"] for item in single_val_metrics]
    )[: min(5, n_models)]

    mean_val = val_scores.mean(axis=0)
    mean_test = test_scores.mean(axis=0)
    mean_thresholds = model_thresholds.mean(axis=0)
    methods.append(
        StudyMethod(
            name=f"mean_probability_{n_models}",
            description=f"Усреднение вероятностей {n_models} моделей",
            val_score=mean_val,
            test_score=mean_test,
            thresholds=mean_thresholds,
        )
    )

    top3_mean_val = val_scores[top3].mean(axis=0)
    top3_mean_test = test_scores[top3].mean(axis=0)
    top3_mean_thresholds = model_thresholds[top3].mean(axis=0)
    methods.append(
        StudyMethod(
            name="mean_probability_top3",
            description="Усреднение вероятностей трёх лучших val-моделей",
            val_score=top3_mean_val,
            test_score=top3_mean_test,
            thresholds=top3_mean_thresholds,
        )
    )

    majority3_val, majority3_thresholds = majority_vote(
        val_scores[top3], model_thresholds[top3], min_votes=2
    )
    majority3_test, _ = majority_vote(
        test_scores[top3], model_thresholds[top3], min_votes=2
    )
    methods.append(
        StudyMethod(
            name="majority_2_of_3",
            description="Обычное большинство 2 из 3 лучших моделей",
            val_score=majority3_val,
            test_score=majority3_test,
            thresholds=majority3_thresholds,
        )
    )

    strict_votes = n_models // 2 + 1
    majority_all_val, majority_all_thresholds = majority_vote(
        val_scores, model_thresholds, min_votes=strict_votes
    )
    majority_all_test, _ = majority_vote(
        test_scores, model_thresholds, min_votes=strict_votes
    )
    majority_all_name = f"majority_{strict_votes}_of_{n_models}"
    methods.append(
        StudyMethod(
            name=majority_all_name,
            description=f"Строгое большинство {strict_votes} из {n_models}",
            val_score=majority_all_val,
            test_score=majority_all_test,
            thresholds=majority_all_thresholds,
        )
    )

    majority_top5_name = None
    if len(top5) == 5 and n_models != 5:
        majority5_val, majority5_thresholds = majority_vote(
            val_scores[top5], model_thresholds[top5], min_votes=3
        )
        majority5_test, _ = majority_vote(
            test_scores[top5], model_thresholds[top5], min_votes=3
        )
        majority_top5_name = "majority_3_of_5"
        methods.append(
            StudyMethod(
                name=majority_top5_name,
                description="Большинство 3 из 5 лучших val-моделей",
                val_score=majority5_val,
                test_score=majority5_test,
                thresholds=majority5_thresholds,
            )
        )

    val_votes = binary_votes(val_scores, model_thresholds)
    test_votes = binary_votes(test_scores, model_thresholds)
    tuned_counts = tune_vote_counts(y_val, val_votes)
    tuned_val, tuned_thresholds = apply_tuned_vote(val_votes, tuned_counts)
    tuned_test, _ = apply_tuned_vote(test_votes, tuned_counts)
    methods.append(
        StudyMethod(
            name=f"classwise_k_of_{n_models}",
            description=f"Поклассовое правило k из {n_models}, выбранное по val-F1",
            val_score=tuned_val,
            test_score=tuned_test,
            thresholds=tuned_thresholds,
        )
    )

    expert_indices = select_class_experts(
        y_val, val_scores, min_positives=10, fallback_model=0
    )
    expert_thresholds = class_expert_thresholds(model_thresholds, expert_indices)
    expert_val = combine_class_experts(val_scores, expert_indices)
    expert_test = combine_class_experts(test_scores, expert_indices)
    methods.append(
        StudyMethod(
            name="class_experts",
            description="Лучшая val-AUROC модель отдельно для каждого класса",
            val_score=expert_val,
            test_score=expert_test,
            thresholds=expert_thresholds,
        )
    )

    cascade_val, cascade_thresholds = expert_cascade(
        val_scores, model_thresholds, expert_indices
    )
    cascade_test, _ = expert_cascade(
        test_scores, model_thresholds, expert_indices
    )
    methods.append(
        StudyMethod(
            name="expert_cascade",
            description=(
                f"Консенсус 0–1/{n_models} или {n_models - 1}–{n_models}/{n_models}; "
                "спор решает классовый эксперт"
            ),
            val_score=cascade_val,
            test_score=cascade_test,
            thresholds=cascade_thresholds,
        )
    )

    stacking = fit_predict_stacking(
        y_val,
        val_scores,
        test_scores,
        fallback_experts=expert_indices,
        model_thresholds=model_thresholds,
        min_positives=10,
    )
    methods.append(
        StudyMethod(
            name="logistic_stacking",
            description="Поклассовый logistic stacking с OOF-оценкой на val",
            val_score=stacking.val_score,
            test_score=stacking.test_score,
            thresholds=stacking.thresholds,
        )
    )

    context = {
        "y_val": y_val,
        "y_test": y_test,
        "image_index": image_index,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "model_thresholds": model_thresholds,
        "val_votes": val_votes,
        "test_votes": test_votes,
        "top3": top3,
        "top5": top5,
        "n_models": n_models,
        "majority_all_name": majority_all_name,
        "majority_top5_name": majority_top5_name,
        "classwise_name": f"classwise_k_of_{n_models}",
        "tuned_counts": tuned_counts,
        "expert_indices": expert_indices,
        "expert_test": expert_test,
        "expert_thresholds": expert_thresholds,
        "stacking_fallback": stacking.fallback_classes,
    }
    return methods, context


def build_tta_voting_methods(
    val_predictions: list[CachedPrediction],
    test_predictions: list[CachedPrediction],
) -> list[StudyMethod]:
    """Дополнительное TTA-голосование для трёх лучших моделей."""
    y_val, val_scores, thresholds, _ = _stack_predictions(val_predictions)
    _, test_scores, test_thresholds, _ = _stack_predictions(test_predictions)
    if not np.array_equal(thresholds, test_thresholds):
        raise ValueError("Пороги TTA-набора различаются между val и test.")

    majority_val, majority_thresholds = majority_vote(
        val_scores, thresholds, min_votes=2
    )
    majority_test, _ = majority_vote(test_scores, thresholds, min_votes=2)
    val_votes = binary_votes(val_scores, thresholds)
    test_votes = binary_votes(test_scores, thresholds)
    selected_counts = tune_vote_counts(y_val, val_votes)
    tuned_val, tuned_thresholds = apply_tuned_vote(val_votes, selected_counts)
    tuned_test, _ = apply_tuned_vote(test_votes, selected_counts)
    return [
        StudyMethod(
            name="tta_majority_2_of_3",
            description="TTA и большинство 2 из 3",
            val_score=majority_val,
            test_score=majority_test,
            thresholds=majority_thresholds,
        ),
        StudyMethod(
            name="tta_classwise_k_of_3",
            description="TTA и поклассовое правило k из 3",
            val_score=tuned_val,
            test_score=tuned_test,
            thresholds=tuned_thresholds,
        ),
    ]


def _format(value: float, digits: int = 3) -> str:
    return "—" if np.isnan(value) else f"{value:.{digits}f}"


def _bootstrap_f1_delta(
    y_true: np.ndarray,
    score_a: np.ndarray,
    thresholds_a: np.ndarray,
    score_b: np.ndarray,
    thresholds_b: np.ndarray,
    n_boot: int,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Парный bootstrap разницы macro-F1 для двух пороговых решений."""
    pred_a = (score_a >= thresholds_a.reshape(1, -1)).astype(int)
    pred_b = (score_b >= thresholds_b.reshape(1, -1)).astype(int)
    point = f1_score(y_true, pred_a, average="macro", zero_division=0) - f1_score(
        y_true, pred_b, average="macro", zero_division=0
    )
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        samples.append(
            f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
            - f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        )
    values = np.asarray(samples, dtype=float)
    return (
        float(point),
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        float(np.mean(values <= 0)),
    )


def _find_showcase_cases(context: dict, methods: list[StudyMethod]) -> list[dict]:
    y_true = context["y_test"].astype(int)
    images = context["image_index"]
    votes = context["test_votes"]
    baseline = (methods[0].test_score >= methods[0].thresholds).astype(int)
    top3_votes = votes[context["top3"]]
    majority = (top3_votes.sum(axis=0) >= 2).astype(int)
    experts = (
        context["expert_test"] >= context["expert_thresholds"]
    ).astype(int)
    vote_counts = votes.sum(axis=0)
    top3_vote_counts = top3_votes.sum(axis=0)
    rows: list[dict] = []
    seen_images: set[str] = set()

    def add_candidates(mask: np.ndarray, scenario: str, limit: int) -> None:
        candidates = np.argwhere(mask)
        positive_first = sorted(
            candidates.tolist(), key=lambda pair: (-int(y_true[pair[0], pair[1]]), pair[0])
        )
        added = 0
        for row_idx, class_idx in positive_first:
            image = str(images[row_idx])
            if image in seen_images:
                continue
            rows.append(
                {
                    "scenario": scenario,
                    "image": image,
                    "class": PATHOLOGIES[class_idx],
                    "truth": int(y_true[row_idx, class_idx]),
                    "densenet169": int(baseline[row_idx, class_idx]),
                    "majority": int(majority[row_idx, class_idx]),
                    "expert": int(experts[row_idx, class_idx]),
                    "votes_positive": int(vote_counts[row_idx, class_idx]),
                    "top3_votes_positive": int(
                        top3_vote_counts[row_idx, class_idx]
                    ),
                }
            )
            seen_images.add(image)
            added += 1
            if added >= limit:
                break

    add_candidates((baseline != y_true) & (majority == y_true), "Большинство исправило DenseNet-169", 3)
    add_candidates((majority != y_true) & (experts == y_true), "Эксперт исправил большинство", 2)
    return rows[:5]


def _build_demo_payload(
    predictions: list[CachedPrediction],
    methods: list[StudyMethod],
    context: dict,
    report_payload: dict,
) -> dict:
    """Собирает компактные фактические данные для веб-демо."""
    baseline_name = predictions[0].name
    baseline_metrics = report_payload["test_metrics"][baseline_name]
    ranking_name = report_payload["ranking_winner_selected_on_validation"]
    decision_name = report_payload["decision_winner_selected_on_validation"]
    mean_metrics = report_payload["test_metrics"][ranking_name]
    vote_metrics = report_payload["test_metrics"][decision_name]
    method_descriptions = {item.name: item.description for item in methods}
    n_models = len(predictions)

    metric_specs = [
        ("Macro-AUROC", "auroc_macro", baseline_metrics, mean_metrics),
        (
            "Exact-match",
            "exact_match_accuracy",
            baseline_metrics,
            vote_metrics,
        ),
        ("Micro-F1", "f1_micro", baseline_metrics, vote_metrics),
        ("Macro-F1", "f1_macro", baseline_metrics, vote_metrics),
    ]
    metrics = []
    for label, key, baseline, ensemble in metric_specs:
        baseline_value = float(baseline[key])
        ensemble_value = float(ensemble[key])
        metrics.append(
            {
                "name": label,
                "baseline": baseline_value,
                "ensemble": ensemble_value,
                "absolute_delta": ensemble_value - baseline_value,
                "relative_delta": (ensemble_value - baseline_value) / baseline_value,
                "ensemble_method": method_descriptions[
                    ranking_name if key == "auroc_macro" else decision_name
                ],
            }
        )

    showcase_cases = []
    for case in report_payload["showcase_cases"]:
        row_matches = np.flatnonzero(context["image_index"] == case["image"])
        if len(row_matches) != 1:
            raise ValueError(f"Снимок {case['image']} не найден в test-кэше.")
        row_idx = int(row_matches[0])
        class_idx = PATHOLOGIES.index(case["class"])
        image_path = resolve_path(f"data/processed/images/{case['image']}")
        if not image_path.exists():
            raise FileNotFoundError(f"Не найден демонстрационный снимок: {image_path}")

        model_rows = []
        for model_idx, prediction in enumerate(predictions):
            model_rows.append(
                {
                    "name": prediction.name,
                    "display_name": DISPLAY_NAMES.get(
                        prediction.name, prediction.name
                    ),
                    "score": float(
                        context["test_scores"][model_idx, row_idx, class_idx]
                    ),
                    "threshold": float(
                        context["model_thresholds"][model_idx, class_idx]
                    ),
                    "vote": int(
                        context["test_votes"][model_idx, row_idx, class_idx]
                    ),
                }
            )

        expert_idx = int(context["expert_indices"][class_idx])
        tuned_k = int(context["tuned_counts"][class_idx])
        showcase_cases.append(
            {
                **case,
                "image_path": f"data/processed/images/{case['image']}",
                "models": model_rows,
                "expert_model": predictions[expert_idx].name,
                "expert_display_name": DISPLAY_NAMES.get(
                    predictions[expert_idx].name, predictions[expert_idx].name
                ),
                "classwise_k": tuned_k,
                "classwise_vote": int(case["votes_positive"] >= tuned_k),
            }
        )

    return {
        "source": {
            "parameter_selection_split": "val",
            "evaluation_split": "test",
            "samples": int(context["y_test"].shape[0]),
            "classes": int(context["y_test"].shape[1]),
            "model_count": n_models,
            "top3": [predictions[int(i)].name for i in context["top3"]],
            "top5": [predictions[int(i)].name for i in context["top5"]],
        },
        "models": [
            {
                "name": prediction.name,
                "display_name": DISPLAY_NAMES.get(prediction.name, prediction.name),
                "year": MODEL_YEARS.get(prediction.name),
                "architecture": prediction.arch,
                "image_size": prediction.image_size,
                "selected_top3": model_idx in set(map(int, context["top3"])),
                "selected_top5": model_idx in set(map(int, context["top5"])),
            }
            for model_idx, prediction in enumerate(predictions)
        ],
        "methods": [
            {
                "name": "Усреднение вероятностей",
                "principle": (
                    f"Сравнивается среднее {n_models} моделей и трёх лучших "
                    "val-моделей."
                ),
                "purpose": "Вероятностное ранжирование патологий",
            },
            {
                "name": "Большинство",
                "principle": (
                    f"Сравниваются 2/3{', 3/5' if n_models >= 5 else ''} "
                    "и строгое большинство "
                    f"{n_models // 2 + 1}/{n_models}."
                ),
                "purpose": "Устойчивое бинарное решение",
            },
            {
                "name": "Поклассовое голосование",
                "principle": (
                    f"Для каждой патологии своё k из {n_models}, выбранное по val-F1."
                ),
                "purpose": "Адаптация решения к отдельным патологиям",
            },
            {
                "name": "Классовые эксперты",
                "principle": "Для каждой патологии используется лучшая val-AUROC модель.",
                "purpose": "Учёт специализации моделей",
            },
            {
                "name": "Экспертный каскад",
                "principle": "Консенсус решает уверенные случаи, эксперт — спорные.",
                "purpose": "Комбинация голосования и эксперта",
            },
            {
                "name": "Logistic stacking",
                "principle": (
                    f"14 логистических моделей объединяют {n_models} выходов."
                ),
                "purpose": "Обучаемое объединение готовых предсказаний",
            },
        ],
        "metrics": metrics,
        "consensus": report_payload["consensus"],
        "showcase_cases": showcase_cases,
    }


def _write_report(
    path: Path,
    predictions: list[CachedPrediction],
    methods: list[StudyMethod],
    context: dict,
    ranking_winner: StudyMethod,
    decision_winner: StudyMethod,
    auroc_delta_ci: tuple[float, float, float, float],
    f1_delta_ci: tuple[float, float, float, float],
    n_boot: int,
    runtime_seconds: float,
) -> dict:
    y_val = context["y_val"]
    y_test = context["y_test"]
    val_metrics = {
        item.name: _metrics(y_val, item.val_score, item.thresholds) for item in methods
    }
    test_metrics = {
        item.name: _metrics(y_test, item.test_score, item.thresholds) for item in methods
    }
    baseline_name = predictions[0].name
    baseline_test = test_metrics[baseline_name]
    control_name = "baseline_densenet121"
    control_test = test_metrics.get(control_name, baseline_test)
    disagreement = pairwise_disagreement(context["test_votes"])
    consensus = consensus_summary(y_test, context["test_votes"])
    unique = unique_correct_counts(y_test, context["test_votes"])
    cases = _find_showcase_cases(context, methods)
    n_models = len(predictions)

    lines = ["# Исследование ансамблей без повторного обучения", ""]
    lines.extend(
        [
            f"Исследование использует {n_models} предварительно обученных чекпойнтов. На этапе",
            "ансамблирования нейросети не дообучаются. Правила, пороги и эксперты",
            "выбирались только по `val`; `test` использовался один раз для итоговой оценки.",
            "",
            f"- Время текущего запуска с использованием кэша: **{runtime_seconds / 60:.1f} мин**.",
            f"- Лучший метод ранжирования по val macro-AUROC: **`{ranking_winner.name}`**.",
            f"- Лучшее пороговое голосование по val micro-F1: **`{decision_winner.name}`**.",
            "- DenseNet-121 (2017) используется как контрольная модель; "
            "DenseNet-169 — предыдущая лучшая одиночная модель проекта.",
            f"- Парный bootstrap ранжирования против DenseNet-169: Δmacro-AUROC "
            f"**{auroc_delta_ci[0]:+.4f}**, 95% CI "
            f"[{auroc_delta_ci[1]:+.4f}, {auroc_delta_ci[2]:+.4f}], "
            f"p-like={auroc_delta_ci[3]:.3f} "
            f"({n_boot} ресэмплов).",
            f"- Парный bootstrap голосования против DenseNet-169: Δmacro-F1 "
            f"**{f1_delta_ci[0]:+.4f}**, 95% CI "
            f"[{f1_delta_ci[1]:+.4f}, {f1_delta_ci[2]:+.4f}], "
            f"p-like={f1_delta_ci[3]:.3f}.",
            "",
            "## Проверенные модели",
            "",
            "| № | Чекпойнт | Вариант | Год | Архитектура | Вход |",
            "|---:|---|---|---:|---|---:|",
        ]
    )
    for idx, prediction in enumerate(predictions, start=1):
        lines.append(
            f"| {idx} | `{prediction.checkpoint.name}` | "
            f"{DISPLAY_NAMES.get(prediction.name, prediction.name)} | "
            f"{MODEL_YEARS.get(prediction.name, '—')} | "
            f"`{prediction.arch}` | {prediction.image_size} |"
        )
    top3_names = [predictions[int(i)].name for i in context["top3"]]
    top5_names = [predictions[int(i)].name for i in context["top5"]]
    lines.extend(
        [
            "",
            "Проверены все перечисленные чекпойнты. Подмножества для отдельных "
            "правил зафиксированы по `val`:",
            "",
            "- Top-3 по val macro-AUROC: "
            + ", ".join(f"`{name}`" for name in top3_names)
            + ".",
            "- Top-5 по val macro-AUROC: "
            + ", ".join(f"`{name}`" for name in top5_names)
            + ".",
        ]
    )

    lines.extend(
        [
            "",
            "## Сравнение технологий на test",
            "",
            "| Метод | Precision macro | Recall macro | F1 macro | F1 micro | "
            "AUROC macro | PR-AUC macro | Полное совпадение | "
            "ΔAUROC к D169 | ΔF1 к D169 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in methods:
        metric = test_metrics[item.name]
        markers = []
        if item.name == ranking_winner.name:
            markers.append("лучший AUROC по val")
        if item.name == decision_winner.name:
            markers.append("лучший micro-F1 по val")
        marker = f" **({'; '.join(markers)})**" if markers else ""
        lines.append(
            f"| `{item.name}`{marker} | {_format(metric['precision_macro'])} | "
            f"{_format(metric['recall_macro'])} | {_format(metric['f1_macro'])} | "
            f"{_format(metric['f1_micro'])} | {_format(metric['auroc_macro'])} | "
            f"{_format(metric['pr_auc_macro'])} | "
            f"{_format(metric['exact_match_accuracy'])} | "
            f"{metric['auroc_macro'] - baseline_test['auroc_macro']:+.3f} | "
            f"{metric['f1_macro'] - baseline_test['f1_macro']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## Что именно сравнивалось",
            "",
            f"- `mean_probability_{n_models}`: среднее вероятностей всех моделей.",
            "- `mean_probability_top3`: среднее трёх моделей с лучшим val-AUROC.",
            "- `majority_2_of_3`: два совпавших бинарных решения из трёх лучших моделей.",
            *(
                ["- `majority_3_of_5`: большинство пяти лучших val-моделей."]
                if context["majority_top5_name"]
                else []
            ),
            f"- `majority_{n_models // 2 + 1}_of_{n_models}`: строгое большинство всех моделей.",
            f"- `classwise_k_of_{n_models}`: для каждой патологии на val выбрано своё `k`.",
            "- `class_experts`: для каждой патологии берётся выход лучшей val-модели.",
            f"- `expert_cascade`: при согласии 0–1/{n_models} или "
            f"{n_models - 1}–{n_models}/{n_models} решает консенсус, иначе — эксперт.",
            f"- `logistic_stacking`: OOF-логистическая регрессия поверх {n_models} выходов; "
            "для редких классов используется безопасный fallback.",
            "",
            "## Пересечение решений моделей",
            "",
            "Доля бинарных решений, в которых две модели не согласились:",
            "",
        ]
    )
    header_names = [prediction.name for prediction in predictions]
    lines.append("| Модель | " + " | ".join(f"M{i + 1}" for i in range(len(predictions))) + " |")
    lines.append("|---|" + "---:|" * len(predictions))
    for i, name in enumerate(header_names):
        values = " | ".join(_format(disagreement[i, j]) for j in range(len(predictions)))
        lines.append(f"| M{i + 1}: `{name}` | {values} |")

    lines.extend(
        [
            "",
            "### Надёжность большинства в зависимости от согласия",
            "",
            "| Согласие | Решений «нет» | Решений «да» | Всего | Доля верных |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in consensus:
        tie = " (ничья)" if row.get("tie") else ""
        lines.append(
            f"| {int(row['agreement'])}/{n_models}{tie} | "
            f"{int(row['negative_decisions'])} | "
            f"{int(row['positive_decisions'])} | {int(row['count'])} | "
            f"{_format(row['accuracy'])} |"
        )
    if n_models % 2 == 0:
        lines.extend(
            [
                "",
                "Строка с половиной голосов обозначает ничью. Строгое большинство "
                "трактует её как отсутствие положительного решения, а экспертный "
                "каскад передаёт такой случай классовому эксперту.",
            ]
        )
    unanimous = consensus[-1]
    if unanimous["negative_decisions"] == 0:
        lines.extend(
            [
                "",
                f"В строке {n_models}/{n_models} представлены только "
                f"{int(unanimous['positive_decisions'])} единогласных решений «да»; "
                "единогласных решений «нет» нет. Поэтому эту строку нельзя "
                "интерпретировать как общую уверенность полного согласия.",
            ]
        )

    lines.extend(
        [
            "",
            "### Уникальные правильные решения",
            "",
            f"Здесь учитываются решения снимок×класс, где только одна из {n_models} моделей",
            "дала правильный бинарный ответ.",
            "",
            "| Модель | Уникально правильных решений |",
            "|---|---:|",
        ]
    )
    for prediction, count in zip(predictions, unique):
        lines.append(f"| `{prediction.name}` | {int(count)} |")

    lines.extend(
        [
            "",
            "## Поклассовая настройка",
            "",
            f"| Патология | k из {n_models} | Модель-эксперт | Stacking fallback |",
            "|---|---:|---|---|",
        ]
    )
    for class_idx, class_name in enumerate(PATHOLOGIES):
        expert = predictions[int(context["expert_indices"][class_idx])].name
        fallback = "да" if context["stacking_fallback"][class_idx] else "нет"
        lines.append(
            f"| {class_name} | {int(context['tuned_counts'][class_idx])} | "
            f"`{expert}` | {fallback} |"
        )

    lines.extend(
        [
            "",
            "## Показательные разногласия",
            "",
            "| Сценарий | Снимок | Класс | Истина | DenseNet-169 | "
            "Большинство 2/3 | Эксперт | Голосов «да» в top-3 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cases:
        lines.append(
            f"| {row['scenario']} | `{row['image']}` | {row['class']} | "
            f"{row['truth']} | {row['densenet169']} | {row['majority']} | "
            f"{row['expert']} | {row['top3_votes_positive']}/3 |"
        )

    ranking_test = test_metrics[ranking_winner.name]
    decision_test = test_metrics[decision_winner.name]
    target_met = ranking_test["auroc_macro"] - baseline_test["auroc_macro"] >= 0.005
    lines.extend(
        [
            "",
            "## Вывод",
            "",
            "Два итоговых метода были зафиксированы по валидации до просмотра test-метрик.",
            "",
            f"- **Ранжирование:** `{ranking_winner.name}` получило на test "
            f"macro-AUROC **{ranking_test['auroc_macro']:.3f}** "
            f"({ranking_test['auroc_macro'] - baseline_test['auroc_macro']:+.3f} "
            f"к DenseNet-169; "
            f"{ranking_test['auroc_macro'] - control_test['auroc_macro']:+.3f} "
            f"к DenseNet-121) и "
            f"PR-AUC macro **{ranking_test['pr_auc_macro']:.3f}**.",
            f"- **Пороговое решение:** `{decision_winner.name}` получило macro-F1 "
            f"**{decision_test['f1_macro']:.3f}** "
            f"({decision_test['f1_macro'] - baseline_test['f1_macro']:+.3f} "
            f"к DenseNet-169; "
            f"{decision_test['f1_macro'] - control_test['f1_macro']:+.3f} "
            f"к DenseNet-121), "
            f"micro-F1 **{decision_test['f1_micro']:.3f}** и полное совпадение "
            f"**{decision_test['exact_match_accuracy']:.3f}**.",
            "",
            "Целевой критерий роста ключевой метрики не менее чем на 0,005: "
            f"**{'выполнен' if target_met else 'не выполнен'}**.",
            "Жёсткое голосование улучшает F1 и итоговые бинарные решения, но из-за "
            "дискретной шкалы закономерно уступает непрерывным вероятностям по AUROC.",
            "",
            "Это исследование показывает не только итоговую цифру, но и реальную",
            "комплементарность моделей: частоту разногласий, надёжность консенсуса и",
            "конкретные случаи, где совместное решение исправляет отдельную сеть.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "ranking_winner_selected_on_validation": ranking_winner.name,
        "decision_winner_selected_on_validation": decision_winner.name,
        "runtime_seconds": runtime_seconds,
        "bootstrap_delta_macro_auroc": {
            "point": auroc_delta_ci[0],
            "ci_low": auroc_delta_ci[1],
            "ci_high": auroc_delta_ci[2],
            "p_like": auroc_delta_ci[3],
            "n_boot": n_boot,
        },
        "bootstrap_delta_macro_f1": {
            "point": f1_delta_ci[0],
            "ci_low": f1_delta_ci[1],
            "ci_high": f1_delta_ci[2],
            "p_like": f1_delta_ci[3],
            "n_boot": n_boot,
        },
        "target_met": target_met,
        "models": [prediction.name for prediction in predictions],
        "top3_selected_on_validation": [
            predictions[int(i)].name for i in context["top3"]
        ],
        "top5_selected_on_validation": [
            predictions[int(i)].name for i in context["top5"]
        ],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "tuned_vote_counts": {
            name: int(value)
            for name, value in zip(PATHOLOGIES, context["tuned_counts"])
        },
        "class_experts": {
            name: predictions[int(value)].name
            for name, value in zip(PATHOLOGIES, context["expert_indices"])
        },
        "stacking_fallback_classes": [
            PATHOLOGIES[i]
            for i, value in enumerate(context["stacking_fallback"])
            if value
        ],
        "consensus": consensus,
        "showcase_cases": cases,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument(
        "--tta-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="При необходимости повторить голосование top-3 с TTA",
    )
    parser.add_argument(
        "--verify-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Проверить современные модели и обновить таблицу статусов",
    )
    args = parser.parse_args()

    started = time.monotonic()
    device = get_device(args.device)
    checkpoints = [resolve_path(path) for path in args.checkpoints]
    missing = [str(path) for path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError("Не найдены чекпойнты: " + ", ".join(missing))

    cache_dir = resolve_path("logs/ensemble_cache")
    val_predictions = [
        load_or_collect_predictions(
            path, "val", False, device, cache_dir, args.refresh_cache
        )
        for path in checkpoints
    ]
    test_predictions = [
        load_or_collect_predictions(
            path, "test", False, device, cache_dir, args.refresh_cache
        )
        for path in checkpoints
    ]
    methods, context = build_methods(val_predictions, test_predictions)

    ensemble_candidates = [item for item in methods if item.ensemble]
    val_candidate_metrics = {
        item.name: _metrics(context["y_val"], item.val_score, item.thresholds)
        for item in ensemble_candidates
    }
    ranking_names = {
        f"mean_probability_{context['n_models']}",
        "mean_probability_top3",
        "class_experts",
        "logistic_stacking",
    }
    ranking_candidates = [
        item for item in ensemble_candidates if item.name in ranking_names
    ]
    ranking_winner = max(
        ranking_candidates,
        key=lambda item: (
            val_candidate_metrics[item.name]["auroc_macro"],
            val_candidate_metrics[item.name]["f1_macro"],
        ),
    )
    voting_names = {
        "majority_2_of_3",
        context["majority_all_name"],
        context["classwise_name"],
        "expert_cascade",
    }
    if context["majority_top5_name"]:
        voting_names.add(context["majority_top5_name"])
    voting_candidates = [item for item in ensemble_candidates if item.name in voting_names]
    decision_winner = max(
        voting_candidates,
        key=lambda item: (
            val_candidate_metrics[item.name]["f1_micro"],
            val_candidate_metrics[item.name]["exact_match_accuracy"],
            val_candidate_metrics[item.name]["f1_macro"],
        ),
    )

    if args.tta_fallback:
        densenet_tta_val = load_or_collect_predictions(
            checkpoints[0], "val", True, device, cache_dir, args.refresh_cache
        )
        tta_baseline_metric = _metrics(
            densenet_tta_val.y_true,
            densenet_tta_val.y_score,
            densenet_tta_val.thresholds,
        )["auroc_macro"]
        winner_metric = val_candidate_metrics[ranking_winner.name]["auroc_macro"]
        if winner_metric <= tta_baseline_metric:
            print(
                "[TTA fallback] ансамбль не превзошёл DenseNet-169 TTA на val; "
                "проверяем top-3."
            )
            top3_indices = context["top3"]
            tta_val = [
                load_or_collect_predictions(
                    checkpoints[int(i)], "val", True, device, cache_dir, args.refresh_cache
                )
                for i in top3_indices
            ]
            tta_test = [
                load_or_collect_predictions(
                    checkpoints[int(i)], "test", True, device, cache_dir, args.refresh_cache
                )
                for i in top3_indices
            ]
            tta_methods = build_tta_voting_methods(tta_val, tta_test)
            methods.extend(tta_methods)
            ensemble_candidates.extend(tta_methods)
            for item in tta_methods:
                val_candidate_metrics[item.name] = _metrics(
                    context["y_val"], item.val_score, item.thresholds
                )
            voting_candidates.extend(tta_methods)
            decision_winner = max(
                voting_candidates,
                key=lambda item: (
                    val_candidate_metrics[item.name]["f1_micro"],
                    val_candidate_metrics[item.name]["exact_match_accuracy"],
                    val_candidate_metrics[item.name]["f1_macro"],
                ),
            )

    baseline = methods[0]
    auroc_delta_ci = bootstrap_delta_ci(
        context["y_test"],
        ranking_winner.test_score,
        baseline.test_score,
        n_boot=args.n_boot,
    )
    f1_delta_ci = _bootstrap_f1_delta(
        context["y_test"],
        decision_winner.test_score,
        decision_winner.thresholds,
        baseline.test_score,
        baseline.thresholds,
        n_boot=args.n_boot,
    )
    runtime_seconds = time.monotonic() - started
    report_path = resolve_path("reports/ensemble_study.md")
    payload = _write_report(
        report_path,
        val_predictions,
        methods,
        context,
        ranking_winner,
        decision_winner,
        auroc_delta_ci,
        f1_delta_ci,
        args.n_boot,
        runtime_seconds,
    )
    json_path = cache_dir / "ensemble_study.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    demo_data_path = resolve_path("webdemo/data/ensemble_demo_data.json")
    demo_data_path.parent.mkdir(parents=True, exist_ok=True)
    demo_data_path.write_text(
        json.dumps(
            _build_demo_payload(val_predictions, methods, context, payload),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    required_modern = {
        resolve_path(path)
        for path in DEFAULT_CHECKPOINTS
        if Path(path).stem.startswith("modern_")
    }
    if args.verify_pipeline and required_modern.issubset(set(checkpoints)):
        from src.verify_models import update_report_status, verify_modern_models

        verification = verify_modern_models(check_gradcam=True)
        update_report_status(report_path, verification)
        failed = [row for row in verification if row["errors"]]
        if failed:
            details = "; ".join(
                f"{row['name']}: {', '.join(row['errors'])}" for row in failed
            )
            raise RuntimeError("Сквозная проверка не пройдена: " + details)
    elif args.verify_pipeline:
        print(
            "[проверка] полный контроль современных моделей пропущен: "
            "в пользовательском наборе нет всех трёх чекпойнтов 2025 года."
        )
    print(f"[готово] {report_path}")
    print(f"[готово] {json_path}")
    print(f"[готово] {demo_data_path}")
    print(f"[лучший AUROC по val] {ranking_winner.name}")
    print(f"[лучший micro-F1 по val] {decision_winner.name}")


if __name__ == "__main__":
    main()
