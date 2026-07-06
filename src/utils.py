"""Утилиты: воспроизводимость (seed), выбор устройства, загрузка конфигов."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Фиксирует seed во всех источниках случайности для воспроизводимости."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # На MPS/CPU полностью детерминированный режим не гарантируется,
        # но фиксация seed даёт стабильное поведение между запусками.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "auto") -> torch.device:
    """Возвращает устройство: MPS (Apple Silicon) → CUDA → CPU.

    Args:
        prefer: "auto" | "mps" | "cuda" | "cpu".
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict[str, Any]:
    """Загружает YAML-конфиг. Поддерживает ключ `_base_` для наследования."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = cfg.pop("_base_", None)
    if base is not None:
        base_path = (path.parent / base).resolve()
        base_cfg = load_config(base_path)
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивно сливает два словаря (override имеет приоритет)."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_path(path: str | Path) -> Path:
    """Приводит путь к абсолютному относительно корня проекта."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def count_parameters(model: torch.nn.Module) -> int:
    """Количество обучаемых параметров модели."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class AverageMeter:
    """Скользящее среднее (для отслеживания loss в цикле обучения)."""

    total: float = 0.0
    count: int = 0
    history: list[float] = field(default_factory=list)

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n
        self.history.append(value)

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0
