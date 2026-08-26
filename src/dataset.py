"""Датасет, аугментации и загрузчики для multi-label классификации.

- `ChestXrayDataset` — чтение предобработанных снимков + бинарные метки.
- `build_transforms` — albumentations-пайплайны (train с аугментациями,
  val/test без; без клинически-искажающих трансформаций).
- `compute_pos_weight` — веса классов для BCE (борьба с дисбалансом).
- `make_weighted_sampler` — WeightedRandomSampler (альтернатива pos_weight).
- `build_dataloaders` — сборка train/val/test DataLoader по конфигу.
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.constants import IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES
from src.utils import resolve_path


def build_transforms(
    size: int,
    train: bool,
    augment: bool = True,
    mean: tuple[float, float, float] | list[float] = IMAGENET_MEAN,
    std: tuple[float, float, float] | list[float] = IMAGENET_STD,
) -> A.Compose:
    """Возвращает albumentations-пайплайн.

    Train (augment=True): h-flip, лёгкие shift/scale/rotate, яркость/контраст,
    опц. CLAHE. Val/test: только resize + нормализация.
    """
    if train and augment:
        return A.Compose(
            [
                A.Resize(size, size),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=10,
                    border_mode=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.15, contrast_limit=0.15, p=0.5
                ),
                A.CLAHE(clip_limit=2.0, p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


class ChestXrayDataset(Dataset):
    """Датасет предобработанных рентгенограмм для multi-label задачи."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: str | Path,
        transforms: A.Compose,
        return_index: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transforms = transforms
        self.return_index = return_index
        self.labels = self.df[PATHOLOGIES].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image_index = self.df.loc[idx, "Image Index"]
        path = self.images_dir / image_index
        # Серый снимок приводится к трём каналам для ImageNet-весов.
        img = np.array(Image.open(path).convert("L"))
        img = np.stack([img, img, img], axis=-1)
        img = self.transforms(image=img)["image"]
        label = torch.from_numpy(self.labels[idx])
        if self.return_index:
            return img, label, image_index
        return img, label


def compute_pos_weight(df: pd.DataFrame) -> torch.Tensor:
    """pos_weight = N_neg / N_pos по каждому классу (по train-сплиту)."""
    labels = df[PATHOLOGIES].values
    pos = labels.sum(axis=0)
    neg = len(df) - pos
    pos_weight = neg / np.clip(pos, 1, None)
    return torch.tensor(pos_weight, dtype=torch.float32)


def make_weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """Сэмплер, повышающий вероятность выбора редких классов.

    Вес снимка = сумма обратных частот его положительных меток
    (снимки без меток получают минимальный вес).
    """
    labels = df[PATHOLOGIES].values
    class_freq = labels.sum(axis=0)
    inv_freq = 1.0 / np.clip(class_freq, 1, None)
    sample_weights = (labels * inv_freq).sum(axis=1)
    sample_weights = np.where(sample_weights == 0, inv_freq.min(), sample_weights)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(df),
        replacement=True,
    )


def _read_split(name: str) -> pd.DataFrame:
    path = resolve_path(f"data/splits/{name}.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Сначала выполните data-пайплайн "
            "(download → preprocess → split)."
        )
    return pd.read_csv(path)


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Собирает train/val/test загрузчики согласно конфигу."""
    data_cfg = cfg["data"]
    size = data_cfg["image_size"]
    batch_size = data_cfg["batch_size"]
    num_workers = data_cfg.get("num_workers", 2)
    augment = data_cfg.get("augment", True)
    use_sampler = data_cfg.get("weighted_sampler", False)
    mean = data_cfg.get("mean", IMAGENET_MEAN)
    std = data_cfg.get("std", IMAGENET_STD)
    images_dir = resolve_path(data_cfg.get("images_dir", "data/processed/images"))

    train_df = _read_split("train")
    val_df = _read_split("val")
    test_df = _read_split("test")

    train_ds = ChestXrayDataset(
        train_df,
        images_dir,
        build_transforms(size, train=True, augment=augment, mean=mean, std=std),
    )
    val_ds = ChestXrayDataset(
        val_df, images_dir, build_transforms(size, train=False, mean=mean, std=std)
    )
    test_ds = ChestXrayDataset(
        test_df, images_dir, build_transforms(size, train=False, mean=mean, std=std)
    )

    sampler = make_weighted_sampler(train_df) if use_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader
