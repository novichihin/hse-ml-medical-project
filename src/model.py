"""Построение моделей для multi-label классификации."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from src.constants import NUM_CLASSES
from src.rapidnet import build_rapidnet_ti


def build_model(
    name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    model_kwargs: dict | None = None,
) -> nn.Module:
    """Создаёт модель с головой на `num_classes` логитов."""
    kwargs = dict(model_kwargs or {})
    if name.lower() == "rapidnet_ti":
        return build_rapidnet_ti(
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )
    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        **kwargs,
    )
    return model


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Возвращает целевой свёрточный слой для Grad-CAM."""
    lname = name.lower()
    if "densenet" in lname:
        return model.features.norm5
    if "convnext" in lname:
        return model.stages[-1].blocks[-1].conv_dw
    if "efficientnet" in lname:
        return model.conv_head
    if "rapidnet" in lname:
        return model.backbone[-1][-1].ffn.conv.conv
    if "pe_core" in lname:
        return model.norm

    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(f"Не удалось определить target layer для '{name}'.")
    return last_conv


def get_gradcam_reshape_transform(model: nn.Module, name: str):
    """Возвращает преобразование токенов ViT в пространственную карту."""
    if "pe_core" not in name.lower():
        return None

    height, width = model.patch_embed.grid_size
    prefix_tokens = int(getattr(model, "num_prefix_tokens", 1))

    def reshape(tokens: torch.Tensor) -> torch.Tensor:
        spatial = tokens[:, prefix_tokens:, :]
        spatial = spatial.reshape(tokens.size(0), height, width, tokens.size(2))
        return spatial.permute(0, 3, 1, 2)

    return reshape


class ModelEMA:
    """Экспоненциальное скользящее среднее весов."""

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
