"""Построение моделей через timm для multi-label классификации (14 сигмоид).

- baseline: densenet121 (эталон CheXNet).
- improved: convnext_tiny, tf_efficientnetv2_s и др. из timm.

Голова заменяется на `num_classes` выходов; сигмоида применяется на этапе
loss (BCEWithLogits) / инференса, а не внутри модели.
Также предоставляется определение целевого слоя для Grad-CAM.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from src.constants import NUM_CLASSES


def build_model(
    name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.0,
) -> nn.Module:
    """Создаёт модель timm с головой на `num_classes` логитов.

    Args:
        name: имя архитектуры timm (напр., 'densenet121', 'convnext_tiny',
            'tf_efficientnetv2_s', 'swin_tiny_patch4_window7_224').
        num_classes: число выходов (14).
        pretrained: инициализация весами ImageNet (transfer learning).
        drop_rate: dropout перед классификатором.
    """
    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Возвращает целевой свёрточный слой для Grad-CAM по типу архитектуры.

    Для большинства CNN подходит последний нормализующий/свёрточный слой
    перед global pooling. Здесь используется универсальная эвристика: берём
    последний модуль Conv2d/BatchNorm2d/LayerNorm2d в графе.
    """
    lname = name.lower()
    # Явные случаи для основных семейств.
    if "densenet" in lname:
        return model.features.norm5
    if "convnext" in lname:
        # depthwise-свёртка последнего блока даёт пространственную карту NCHW.
        return model.stages[-1].blocks[-1].conv_dw
    if "efficientnet" in lname:
        return model.conv_head

    # Универсальный фолбэк: последний Conv2d.
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(f"Не удалось определить target layer для '{name}'.")
    return last_conv


class ModelEMA:
    """Экспоненциальное скользящее среднее весов (стабилизирует метрики)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        import copy

        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)
