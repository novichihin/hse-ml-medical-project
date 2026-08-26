"""Обучение модели по YAML-конфигу.

Возможности: AdamW, cosine LR + warmup (per-step), early stopping по val
macro-AUROC, сохранение лучшего чекпойнта, TensorBoard, опц. EMA, grad clip,
накопление градиента, TTA при валидации. AMP включается только на CUDA.

Использование:
    python -m src.train --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from src.dataset import build_dataloaders, compute_pos_weight
from src.engine import collect_predictions, train_one_epoch
from src.losses import build_loss
from src.metrics import macro_auroc, per_class_auroc, tune_thresholds
from src.model import ModelEMA, build_model
from src.utils import (
    count_parameters,
    get_device,
    load_config,
    resolve_path,
    set_seed,
)
from src.constants import HARD_CLASSES, IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES
import pandas as pd


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    """LambdaLR: линейный warmup → косинусный спад до 0."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_training(cfg: dict, device: str = "auto") -> tuple[Path, float]:
    """Обучает модель по конфигу. Возвращает (путь_к_чекпойнту, best_val_auroc)."""
    run_name = cfg.get("run_name", "run")
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = get_device(device)
    print(f"[cfg] run={run_name} | device={device} | seed={seed}")

    train_loader, val_loader, _ = build_dataloaders(cfg)

    train_df = pd.read_csv(resolve_path("data/splits/train.csv"))
    pos_weight = compute_pos_weight(train_df).to(device)

    model_cfg = cfg["model"]
    model = build_model(
        model_cfg["name"],
        pretrained=model_cfg.get("pretrained", True),
        drop_rate=model_cfg.get("drop_rate", 0.0),
        model_kwargs=model_cfg.get("kwargs"),
    ).to(device)
    print(f"[model] {model_cfg['name']} | параметров: {count_parameters(model):,}")

    loss_cfg = cfg.get("loss", {"name": "weighted_bce"})
    criterion = build_loss(
        loss_cfg["name"],
        pos_weight=pos_weight,
        focal_gamma=loss_cfg.get("gamma", 2.0),
        focal_alpha=loss_cfg.get("alpha", 0.25),
    )

    train_cfg = cfg["train"]
    epochs = train_cfg["epochs"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    accum_steps = train_cfg.get("accum_steps", 1)
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(train_cfg.get("warmup_frac", 0.05) * total_steps)
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps)

    ema = ModelEMA(model, decay=train_cfg["ema_decay"]) if train_cfg.get("ema") else None
    use_tta = train_cfg.get("val_tta", False)

    tb_dir = resolve_path(f"reports/tb/{run_name}")
    writer = SummaryWriter(str(tb_dir))
    models_dir = resolve_path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{run_name}.pt"

    best_auroc = -1.0
    patience = train_cfg.get("early_stop_patience", 5)
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_amp=train_cfg.get("amp", False),
            grad_clip=train_cfg.get("grad_clip"),
            accum_steps=accum_steps,
            ema=ema,
            scheduler=scheduler,
        )

        eval_model = ema.ema if ema is not None else model
        y_true, y_score = collect_predictions(eval_model, val_loader, device, tta=use_tta)
        val_macro = macro_auroc(y_true, y_score)
        pc = per_class_auroc(y_true, y_score)
        hard_mean = sum(pc[c] for c in HARD_CLASSES) / len(HARD_CLASSES)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[epoch {epoch:02d}/{epochs}] loss={train_loss:.4f} "
            f"val_macroAUROC={val_macro:.4f} hard={hard_mean:.4f} lr={lr_now:.2e}"
        )
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("auroc/val_macro", val_macro, epoch)
        writer.add_scalar("auroc/val_hard_mean", hard_mean, epoch)
        writer.add_scalar("lr", lr_now, epoch)
        for cls in PATHOLOGIES:
            writer.add_scalar(f"auroc_val/{cls}", pc[cls], epoch)

        if val_macro > best_auroc:
            best_auroc = val_macro
            epochs_no_improve = 0
            thresholds = tune_thresholds(y_true, y_score)
            torch.save(
                {
                    "model_state": eval_model.state_dict(),
                    "run_name": run_name,
                    "arch": model_cfg["name"],
                    "model_kwargs": dict(model_cfg.get("kwargs", {})),
                    "num_classes": len(PATHOLOGIES),
                    "image_size": cfg["data"]["image_size"],
                    "normalization": {
                        "mean": list(cfg["data"].get("mean", IMAGENET_MEAN)),
                        "std": list(cfg["data"].get("std", IMAGENET_STD)),
                    },
                    "class_names": PATHOLOGIES,
                    "thresholds": thresholds.tolist(),
                    "val_macro_auroc": best_auroc,
                    "epoch": epoch,
                    "config": cfg,
                },
                ckpt_path,
            )
            print(f"    [save] лучший чекпойнт (val_macroAUROC={best_auroc:.4f}) → {ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[early-stop] нет улучшения {patience} эпох подряд.")
                break

    writer.close()
    print(f"[done] Лучший val macro-AUROC={best_auroc:.4f}. Чекпойнт: {ckpt_path}")
    return ckpt_path, best_auroc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_training(cfg, device=args.device)


if __name__ == "__main__":
    main()
