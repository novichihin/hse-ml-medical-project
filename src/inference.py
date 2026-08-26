"""Инференс-сервис: единый Predictor для бота и веб-демо.

Загружает чекпойнт, препроцессит изображение, выдаёт 14 вероятностей,
применяет пороги (из чекпойнта) и строит Grad-CAM для наиболее вероятного
класса.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.constants import DISCLAIMER, IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES
from src.dataset import build_transforms
from src.gradcam import compute_gradcam, overlay_heatmap, _denormalize
from src.model import build_model
from src.utils import get_device


@dataclass
class PredictionResult:
    """Результат предсказания для одного снимка."""

    probs: dict[str, float]
    thresholds: dict[str, float]
    positive: list[tuple[str, float]]  # классы выше порога, по убыванию
    top: list[tuple[str, float]]       # топ-k по вероятности
    gradcam_class: str | None = None
    gradcam_image: Image.Image | None = field(default=None, repr=False)
    disclaimer: str = DISCLAIMER


class Predictor:
    """Инференс-обёртка над обученной моделью."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.device = get_device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.arch = ckpt["arch"]
        self.image_size = ckpt["image_size"]
        self.class_names = ckpt.get("class_names", PATHOLOGIES)
        self.thresholds = np.array(ckpt.get("thresholds", [0.5] * len(self.class_names)))
        self.model = build_model(
            self.arch,
            num_classes=len(self.class_names),
            pretrained=False,
            model_kwargs=ckpt.get("model_kwargs"),
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        normalization = ckpt.get("normalization", {})
        self.mean = normalization.get("mean", IMAGENET_MEAN)
        self.std = normalization.get("std", IMAGENET_STD)
        self.transform = build_transforms(
            self.image_size,
            train=False,
            mean=self.mean,
            std=self.std,
        )

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        arr = np.stack([np.array(image.convert("L"))] * 3, axis=-1)
        return self.transform(image=arr)["image"]

    @torch.no_grad()
    def _forward(self, tensor: torch.Tensor) -> np.ndarray:
        logits = self.model(tensor.unsqueeze(0).to(self.device))
        return torch.sigmoid(logits)[0].cpu().numpy()

    def predict(
        self,
        image: Image.Image | str | Path,
        top_k: int = 5,
        with_gradcam: bool = True,
    ) -> PredictionResult:
        """Предсказывает патологии по снимку и строит Grad-CAM для топ-класса."""
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        tensor = self._preprocess(image)
        probs = self._forward(tensor)

        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(self.class_names)}
        thr_dict = {cls: float(self.thresholds[i]) for i, cls in enumerate(self.class_names)}

        positive = sorted(
            [(cls, prob_dict[cls]) for i, cls in enumerate(self.class_names)
             if probs[i] >= self.thresholds[i]],
            key=lambda x: -x[1],
        )
        top = sorted(prob_dict.items(), key=lambda x: -x[1])[:top_k]

        gradcam_img = None
        gradcam_cls = None
        if with_gradcam:
            positive_indices = np.flatnonzero(probs >= self.thresholds)
            if positive_indices.size:
                top_idx = int(positive_indices[np.argmax(probs[positive_indices])])
            else:
                top_idx = int(np.argmax(probs))
            gradcam_cls = self.class_names[top_idx]
            heatmap = compute_gradcam(self.model, self.arch, tensor, top_idx, self.device)
            gradcam_img = overlay_heatmap(
                _denormalize(tensor, self.mean, self.std), heatmap
            )

        return PredictionResult(
            probs=prob_dict,
            thresholds=thr_dict,
            positive=positive,
            top=top,
            gradcam_class=gradcam_cls,
            gradcam_image=gradcam_img,
        )

    def format_text(self, result: PredictionResult) -> str:
        """Формирует текстовый ответ (для бота)."""
        lines = ["🩻 Результат анализа рентгенограммы\n"]
        if result.positive:
            lines.append("Вероятные патологии (выше порога):")
            for cls, p in result.positive:
                lines.append(f"  • {cls}: {p * 100:.1f}%")
        else:
            lines.append("Патологий выше порога не обнаружено.")
        lines.append("\nТоп по вероятности:")
        for cls, p in result.top:
            lines.append(f"  {cls}: {p * 100:.1f}%")
        if result.gradcam_class:
            lines.append(f"\nGrad-CAM показывает зоны внимания для: {result.gradcam_class}")
        lines.append(f"\n⚠️ {result.disclaimer}")
        return "\n".join(lines)


def find_default_checkpoint() -> Path | None:
    """Ищет основной доступный чекпойнт."""
    from src.utils import resolve_path

    models_dir = resolve_path("models")
    for name in (
        "improved_densenet169.pt",
        "modern_mambaout_femto.pt",
        "modern_rapidnet_ti.pt",
        "modern_pe_core_tiny.pt",
        "improved_effnetv2_s.pt",
        "baseline_densenet121.pt",
    ):
        p = models_dir / name
        if p.exists():
            return p
    candidates = sorted(models_dir.glob("*.pt"))
    return candidates[0] if candidates else None
