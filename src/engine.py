"""Общие процедуры прохода по данным: одна эпоха обучения и сбор предсказаний.

train_one_epoch — шаг оптимизатора (AMP только на CUDA).
collect_predictions — вероятности на loader, опционально с TTA (горизонтальный флип).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import AverageMeter


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    grad_clip: float | None = None,
    accum_steps: int = 1,
    ema=None,
    scheduler=None,
) -> float:
    """Один проход обучения. Возвращает средний loss.

    AMP включается только на CUDA; на MPS/CPU выполняется обычный проход
    (autocast на MPS ограничен и может ломать градиенты).
    """
    model.train()
    meter = AverageMeter()
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(tqdm(loader, desc="train", leave=False)):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if amp_enabled:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, targets) / accum_steps
            scaler.scale(loss).backward()
        else:
            logits = model(images)
            loss = criterion(logits, targets) / accum_steps
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if grad_clip is not None:
                if amp_enabled:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            if scheduler is not None:
                scheduler.step()

        meter.update(loss.item() * accum_steps, images.size(0))
    return meter.avg


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Прогоняет модель по loader, возвращает (y_true, y_score) в [0,1].

    tta=True: усреднение с горизонтальным флипом (test-time augmentation).
    """
    model.eval()
    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for images, targets in tqdm(loader, desc="infer", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits)
        if tta:
            logits_flip = model(torch.flip(images, dims=[3]))
            probs = (probs + torch.sigmoid(logits_flip)) / 2.0
        all_scores.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())
    return np.concatenate(all_targets), np.concatenate(all_scores)
