"""Функции потерь для multi-label классификации.

- weighted BCEWithLogits (pos_weight по классам) — база против дисбаланса.
- multi-label focal loss — фокус на трудных/редких примерах (для абляции).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-label focal loss поверх BCEWithLogits.

    L = -alpha * (1 - p_t)^gamma * log(p_t), где p_t — вероятность истинного
    класса. Поддерживает pos_weight для дополнительного учёта дисбаланса.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        pos_weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.register_buffer(
            "pos_weight", pos_weight if pos_weight is not None else None
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_term = (1.0 - p_t).pow(self.gamma)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * focal_term * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    name: str,
    pos_weight: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
) -> nn.Module:
    """Фабрика функций потерь.

    Args:
        name: 'bce' | 'weighted_bce' | 'focal'.
        pos_weight: веса классов (для weighted_bce и опционально focal).
    """
    name = name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if name == "focal":
        return FocalLoss(
            gamma=focal_gamma, alpha=focal_alpha, pos_weight=pos_weight
        )
    raise ValueError(f"Неизвестная функция потерь: {name}")
