"""Общие константы проекта: классы патологий и базовые метрики CheXNet."""

from __future__ import annotations

# 14 патологий ChestX-ray14 (порядок фиксирован и используется везде).
PATHOLOGIES: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

NUM_CLASSES: int = len(PATHOLOGIES)

# Метка "No Finding" в исходном CSV означает отсутствие всех 14 патологий.
NO_FINDING_LABEL: str = "No Finding"

# Базовые (целевые) значения AUROC из статьи CheXNet (Rajpurkar et al., 2017).
# Используются как литературный эталон в сравнительных таблицах.
CHEXNET_BASELINE_AUROC: dict[str, float] = {
    "Atelectasis": 0.809,
    "Cardiomegaly": 0.925,
    "Effusion": 0.864,
    "Infiltration": 0.735,
    "Mass": 0.868,
    "Nodule": 0.780,
    "Pneumonia": 0.768,
    "Pneumothorax": 0.889,
    "Consolidation": 0.790,
    "Edema": 0.888,
    "Emphysema": 0.937,
    "Fibrosis": 0.805,
    "Pleural_Thickening": 0.806,
    "Hernia": 0.916,
}

CHEXNET_MACRO_AUROC: float = 0.841

# "Трудные" классы — на них ищем основной прирост (см. ТЗ, раздел 5).
HARD_CLASSES: list[str] = ["Infiltration", "Pneumonia", "Nodule"]

# Нормализация ImageNet (для transfer learning).
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DISCLAIMER: str = (
    "Это учебно-исследовательский проект. Система НЕ является медицинским "
    "изделием и НЕ предназначена для постановки клинического диагноза. "
    "Результаты носят демонстрационный характер."
)
