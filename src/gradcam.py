"""Grad-CAM: тепловые карты зон внимания модели.

Предоставляет:
- `compute_gradcam` — карта важности для заданного класса;
- `overlay_heatmap` — наложение карты на исходный снимок;
- CLI-режим: галерея по каждому из 14 классов + разбор ошибок модели
  (сохранение в `reports/gradcam/`).

Проверяем, что модель «смотрит» на анатомически осмысленные области, а не на
артефакты (надписи, маркеры).

Использование:
    python -m src.gradcam --checkpoint models/improved_densenet169.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.constants import IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES
from src.dataset import build_transforms
from src.model import get_gradcam_reshape_transform, get_gradcam_target_layer
from src.utils import get_device, resolve_path

GRADCAM_DIR = resolve_path("reports/gradcam")


def _denormalize(
    tensor: torch.Tensor,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
) -> np.ndarray:
    """Возвращает изображение [H,W,3] в [0,1] из нормализованного тензора."""
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    img = tensor.cpu().numpy() * std + mean
    img = np.clip(img.transpose(1, 2, 0), 0, 1)
    return img


def compute_gradcam(
    model: torch.nn.Module,
    arch_name: str,
    input_tensor: torch.Tensor,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """Grad-CAM карта [H,W] в [0,1] для класса target_class."""
    target_layer = get_gradcam_target_layer(model, arch_name)
    reshape_transform = get_gradcam_reshape_transform(model, arch_name)
    cam = GradCAM(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_transform,
    )
    grayscale = cam(
        input_tensor=input_tensor.unsqueeze(0).to(device),
        targets=[ClassifierOutputTarget(target_class)],
    )[0]
    return grayscale


def overlay_heatmap(base_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5):
    """Накладывает тепловую карту (jet) на изображение [0,1]. Возвращает PIL."""
    import matplotlib.cm as cm

    colored = cm.jet(heatmap)[:, :, :3]
    overlay = (1 - alpha) * base_img + alpha * colored
    overlay = np.clip(overlay, 0, 1)
    return Image.fromarray((overlay * 255).astype(np.uint8))


def _load_ckpt(path: str | Path, device: torch.device):
    from src.model import build_model

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        ckpt["arch"],
        num_classes=ckpt["num_classes"],
        pretrained=False,
        model_kwargs=ckpt.get("model_kwargs"),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def build_gallery(ckpt_path: str, device: torch.device, split: str = "test") -> None:
    """Для каждого класса подбирает положительный пример и рисует Grad-CAM."""
    import pandas as pd

    model, ckpt = _load_ckpt(ckpt_path, device)
    arch = ckpt["arch"]
    size = ckpt["image_size"]
    normalization = ckpt.get("normalization", {})
    mean = normalization.get("mean", IMAGENET_MEAN)
    std = normalization.get("std", IMAGENET_STD)
    transform = build_transforms(size, train=False, mean=mean, std=std)
    images_dir = resolve_path("data/processed/images")
    df = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))

    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[gradcam] галерея по классам → {GRADCAM_DIR}")

    for cls_idx, cls in enumerate(PATHOLOGIES):
        positives = df[df[cls] == 1]
        if positives.empty:
            print(f"  [skip] {cls}: нет положительных примеров в {split}")
            continue
        row = positives.iloc[0]
        img_pil = Image.open(images_dir / row["Image Index"]).convert("L")
        arr = np.stack([np.array(img_pil)] * 3, axis=-1)
        tensor = transform(image=arr)["image"]

        heatmap = compute_gradcam(model, arch, tensor, cls_idx, device)
        base = _denormalize(tensor, mean, std)
        overlay = overlay_heatmap(base, heatmap)
        overlay.save(GRADCAM_DIR / f"class_{cls_idx:02d}_{cls}.png")
        print(f"  [ok] {cls}")


def error_analysis(
    ckpt_path: str, device: torch.device, split: str = "test", n: int = 4
) -> None:
    """Grad-CAM для нескольких ошибочных предсказаний (FN/FP)."""
    import pandas as pd

    from src.dataset import ChestXrayDataset
    from src.engine import collect_predictions
    from torch.utils.data import DataLoader

    model, ckpt = _load_ckpt(ckpt_path, device)
    arch, size = ckpt["arch"], ckpt["image_size"]
    normalization = ckpt.get("normalization", {})
    mean = normalization.get("mean", IMAGENET_MEAN)
    std = normalization.get("std", IMAGENET_STD)
    thresholds = np.array(ckpt.get("thresholds", [0.5] * len(PATHOLOGIES)))
    transform = build_transforms(size, train=False, mean=mean, std=std)
    images_dir = resolve_path("data/processed/images")
    df = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))

    ds = ChestXrayDataset(df, images_dir, transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    y_true, y_score = collect_predictions(model, loader, device)
    y_pred = (y_score >= thresholds).astype(int)

    err_dir = GRADCAM_DIR / "errors"
    err_dir.mkdir(parents=True, exist_ok=True)
    errors = np.argwhere(y_pred != y_true)
    print(f"[gradcam] разбор ошибок → {err_dir} (найдено ошибок: {len(errors)})")

    for k, (i, cls_idx) in enumerate(errors[:n]):
        row = df.iloc[i]
        img_pil = Image.open(images_dir / row["Image Index"]).convert("L")
        arr = np.stack([np.array(img_pil)] * 3, axis=-1)
        tensor = transform(image=arr)["image"]
        heatmap = compute_gradcam(model, arch, tensor, int(cls_idx), device)
        overlay = overlay_heatmap(_denormalize(tensor, mean, std), heatmap)
        cls = PATHOLOGIES[cls_idx]
        kind = "FN" if y_true[i, cls_idx] == 1 else "FP"
        overlay.save(err_dir / f"err{k}_{kind}_{cls}_p{y_score[i, cls_idx]:.2f}.png")
        print(f"  [ok] {kind} {cls} p={y_score[i, cls_idx]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--errors", type=int, default=4, help="Число ошибок для разбора")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    build_gallery(args.checkpoint, device, args.split)
    error_analysis(args.checkpoint, device, args.split, n=args.errors)


if __name__ == "__main__":
    main()
