"""Обучение и оценка реестра архитектур на одинаковых условиях.

Сравнивает разные семейства моделей на одном split, предобработке, потере,
аугментации и коде метрик — честное сравнение без смены протокола.

    python -m src.run_model_zoo --epochs 5 --device auto --tta --n-boot 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.evaluate import compare_checkpoints, evaluate_checkpoint
from src.model_zoo import selected_specs, write_model_zoo_report
from src.train import run_training
from src.utils import _deep_merge, get_device, load_config, resolve_path


def build_zoo_config(
    base_cfg: dict,
    spec,
    epochs: int,
    image_size: int,
    batch_size: int,
    pretrained: bool,
) -> dict:
    """Собирает конфиг честного сравнения на основе общего base-конфига."""
    overrides = {
        "run_name": f"zoo_{spec.slug}",
        "model": {
            "name": spec.timm_name,
            "pretrained": pretrained,
            "drop_rate": spec.drop_rate,
        },
        "data": {
            "image_size": image_size,
            "batch_size": batch_size,
            "augment": True,
            "weighted_sampler": False,
        },
        "loss": {"name": "weighted_bce"},
        "train": {
            "epochs": epochs,
            "val_tta": False,
            "ema": False,
        },
    }
    return _deep_merge(base_cfg, overrides)


def checkpoint_path(spec) -> Path:
    return resolve_path("models") / f"zoo_{spec.slug}.pt"


def rank_on_validation(
    ckpts: list[Path], device: torch.device, tta: bool
) -> list[tuple[float, Path]]:
    """Ранжирует чекпойнты по macro-AUROC на валидации перед тестовым ансамблем."""
    ranked: list[tuple[float, Path]] = []
    for ckpt in ckpts:
        result, _, _, _ = evaluate_checkpoint(
            ckpt,
            device,
            split="val",
            tta=tta,
            n_boot=0,
            write_artifacts=False,
            verbose=False,
        )
        ranked.append((result["summary"]["auroc_macro"], ckpt))
        print(f"[val] {ckpt.stem}: macro-AUROC={result['summary']['auroc_macro']:.3f}")
    return sorted(ranked, key=lambda item: item[0], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only", nargs="+", help="Ограничить выбранными slug/timm-именами")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--n-boot", type=int, default=0)
    parser.add_argument("--ensemble-top-k", type=int, default=3)
    parser.add_argument("--sort-by", default="auroc_macro")
    args = parser.parse_args()

    base_cfg = load_config(resolve_path("configs/base.yaml"))
    specs = selected_specs(only=args.only, limit=args.limit)
    if not specs:
        raise SystemExit("Не выбрано ни одной архитектуры.")

    write_model_zoo_report(resolve_path("reports/model_zoo.md"), pretrained=args.pretrained)
    device = get_device(args.device)
    ckpts: list[Path] = []

    for spec in specs:
        ckpt = checkpoint_path(spec)
        if ckpt.exists() and not args.retrain:
            print(f"[пропуск] {ckpt} уже существует; для переобучения используйте --retrain.")
        else:
            cfg = build_zoo_config(
                base_cfg,
                spec,
                epochs=args.epochs,
                image_size=args.image_size,
                batch_size=args.batch_size,
                pretrained=args.pretrained,
            )
            print(f"\n########## ОБУЧЕНИЕ {cfg['run_name']} ({spec.timm_name}) ##########")
            ckpt, _ = run_training(cfg, device=str(device))
        ckpts.append(ckpt)

    ranked = rank_on_validation(ckpts, device, tta=args.tta)
    top_k = max(0, min(args.ensemble_top_k, len(ranked)))
    ensemble_ckpts = [path for _, path in ranked[:top_k]] if top_k >= 2 else None
    if ensemble_ckpts:
        print("[ансамбль] top-K по валидации:", ", ".join(p.stem for p in ensemble_ckpts))

    compare_checkpoints(
        ckpts,
        device,
        split="test",
        tta=args.tta,
        n_boot=args.n_boot,
        sort_by=args.sort_by,
        ensemble_ckpts=ensemble_ckpts,
    )


if __name__ == "__main__":
    main()
