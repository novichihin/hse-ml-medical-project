"""Единый протокол обучения шести моделей для демонстрации на защите.

Проверка и вывод таблицы:
    python equal_training_protocol_20_epochs.py

Последовательный повторный прогон (создаёт только новые defense20_* артефакты):
    python equal_training_protocol_20_epochs.py --run --device auto
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Architecture:

    slug: str
    model_name: str
    model_kwargs: tuple[tuple[str, object], ...] = ()


ARCHITECTURES: tuple[Architecture, ...] = (
    Architecture("densenet121", "densenet121"),
    Architecture("densenet169", "densenet169"),
    Architecture("efficientnetv2_s", "efficientnetv2_rw_s"),
    Architecture("mambaout_femto", "mambaout_femto"),
    Architecture("rapidnet_ti", "rapidnet_ti"),
    Architecture(
        "pe_core_t16",
        "vit_pe_core_tiny_patch16_384.fb",
        (("img_size", 224),),
    ),
)


# Общая часть конфигурации одинакова для всех шести архитектур.
COMMON_CONFIG: dict = {
    "seed": 42,
    "data": {
        "image_size": 224,
        "batch_size": 32,
        "num_workers": 0,
        "augment": True,
        "weighted_sampler": False,
        "images_dir": "data/processed/images",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "model": {
        "pretrained": True,
        "drop_rate": 0.0,
    },
    "loss": {
        "name": "weighted_bce",
        "gamma": 2.0,
        "alpha": 0.25,
    },
    "train": {
        "epochs": 20,
        "lr": 1.0e-4,
        "weight_decay": 1.0e-4,
        "warmup_frac": 0.05,
        "amp": False,
        "grad_clip": 5.0,
        "accum_steps": 1,
        "ema": False,
        "ema_decay": 0.999,
        "val_tta": False,
        "early_stop_patience": 7,
    },
}


COMMON_PATHS: tuple[tuple[str, ...], ...] = (
    ("seed",),
    ("data", "image_size"),
    ("data", "batch_size"),
    ("data", "num_workers"),
    ("data", "augment"),
    ("data", "weighted_sampler"),
    ("data", "images_dir"),
    ("data", "mean"),
    ("data", "std"),
    ("model", "pretrained"),
    ("model", "drop_rate"),
    ("loss", "name"),
    ("train", "epochs"),
    ("train", "lr"),
    ("train", "weight_decay"),
    ("train", "warmup_frac"),
    ("train", "amp"),
    ("train", "grad_clip"),
    ("train", "accum_steps"),
    ("train", "ema"),
    ("train", "val_tta"),
    ("train", "early_stop_patience"),
)


def build_config(architecture: Architecture) -> dict:
    """Создаёт независимую копию единого конфига для одной архитектуры."""

    config = copy.deepcopy(COMMON_CONFIG)
    config["run_name"] = f"defense20_{architecture.slug}"
    config["model"]["name"] = architecture.model_name
    config["model"]["kwargs"] = dict(architecture.model_kwargs)
    return config


def nested_value(config: dict, path: tuple[str, ...]):
    value = config
    for key in path:
        value = value[key]
    return value


def validate_equal_conditions(configs: list[dict]) -> None:
    """Доказывает равенство всех условий, кроме имени архитектуры/запуска."""

    assert len(configs) == 6, "В сравнении должны участвовать ровно шесть моделей."
    reference = configs[0]
    for config in configs[1:]:
        for path in COMMON_PATHS:
            assert nested_value(config, path) == nested_value(reference, path), (
                "Не совпадает общее условие: " + ".".join(path)
            )

    assert reference["train"]["epochs"] == 20
    assert reference["train"]["early_stop_patience"] == 7
    assert reference["loss"]["name"] == "weighted_bce"
    assert reference["train"]["lr"] == 1.0e-4
    assert reference["train"]["weight_decay"] == 1.0e-4
    assert len({config["run_name"] for config in configs}) == len(configs)


def print_protocol(configs: list[dict]) -> None:
    """Печатает компактное подтверждение одинакового протокола."""

    headers = (
        "Модель",
        "Эпохи",
        "Patience",
        "Размер",
        "Batch",
        "Loss",
        "LR",
        "WD",
        "Seed",
    )
    rows = []
    for config in configs:
        rows.append(
            (
                config["model"]["name"],
                str(config["train"]["epochs"]),
                str(config["train"]["early_stop_patience"]),
                str(config["data"]["image_size"]),
                str(config["data"]["batch_size"]),
                config["loss"]["name"],
                f"{config['train']['lr']:.0e}",
                f"{config['train']['weight_decay']:.0e}",
                str(config["seed"]),
            )
        )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def format_row(row: tuple[str, ...]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))

    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))
    print(
        "\nВсе общие условия совпадают. Лучший чекпойнт сохраняется по "
        "val macro-AUROC; early stopping может завершить отдельный запуск "
        "раньше 20-й эпохи, но правило patience=7 одинаково для всех моделей."
    )


def run_training(configs: list[dict], device: str) -> None:
    """Последовательно запускает повторный прогон, не перезаписывая артефакты."""

    from src.train import run_training as train_one_model

    models_dir = PROJECT_ROOT / "models"
    existing = [
        models_dir / f"{config['run_name']}.pt"
        for config in configs
        if (models_dir / f"{config['run_name']}.pt").exists()
    ]
    if existing:
        paths = "\n".join(f"  - {path}" for path in existing)
        raise SystemExit(
            "Повторный прогон остановлен: новые defense20-чекпойнты уже существуют:\n"
            + paths
        )

    for index, config in enumerate(configs, start=1):
        print(
            f"\n[{index}/{len(configs)}] {config['model']['name']} — "
            "единый протокол 20 эпох, patience=7"
        )
        train_one_model(config, device=device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка единого 20-эпохового протокола шести моделей."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="последовательно обучить все модели и создать defense20_* чекпойнты",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="устройство для необязательного повторного обучения",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = [build_config(architecture) for architecture in ARCHITECTURES]
    validate_equal_conditions(configs)
    print_protocol(configs)
    if args.run:
        run_training(configs, device=args.device)


if __name__ == "__main__":
    main()
