"""Абляционное исследование: матрица экспериментов + сводная таблица.

Изучаемые факторы (ТЗ, раздел 7.6):
  1. Архитектура: DenseNet-121 vs DenseNet-169 vs EfficientNetV2-S.
  2. Разрешение входа: 224 vs 256.
  3. Функция потерь: BCE vs weighted-BCE vs focal.
  4. Аугментации.

Каждый уникальный конфиг обучается один раз (общие конфиги кэшируются, чтобы,
например, не переобучать общий densenet121@224 для каждой группы) и оценивается
на test; собираются macro-AUROC (± TTA) и среднее по «трудным» классам. Результат —
`reports/ablations.md`.

Архитектуры подобраны MPS-дружелюбными (ConvNeXt/tf_efficientnetv2 на MPS дают
частичный CPU-fallback и на порядок медленнее — исключены).

По умолчанию используется малое число эпох (быстрый прогон на CPU/MPS);
увеличьте `--epochs` для более сильных результатов.

Использование:
    python -m src.run_ablations --epochs 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.constants import HARD_CLASSES
from src.evaluate import get_scores
from src.metrics import macro_auroc, per_class_auroc
from src.train import run_training
from src.utils import get_device, load_config, resolve_path, _deep_merge

REPORTS_DIR = resolve_path("reports")


def ablation_specs() -> list[dict]:
    """Матрица абляций (MPS-дружелюбные архитектуры).

    Каждый спек: group, label, overrides. Идентичные конфиги обучаются один раз
    (кэш по ключу конфига), поэтому общий densenet121@224/wbce/aug фигурирует
    сразу в нескольких группах без повторного обучения.
    """
    dn121 = {"model": {"name": "densenet121"}}
    return [
        # (1) Архитектура при равных условиях (224px, weighted_bce, aug on).
        {"group": "1. Архитектура", "label": "densenet121",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224}, "loss": {"name": "weighted_bce"}})},
        {"group": "1. Архитектура", "label": "densenet169",
         "overrides": {"model": {"name": "densenet169"}, "data": {"image_size": 224}, "loss": {"name": "weighted_bce"}}},
        {"group": "1. Архитектура", "label": "efficientnetv2_s",
         "overrides": {"model": {"name": "efficientnetv2_rw_s"}, "data": {"image_size": 224}, "loss": {"name": "weighted_bce"}}},
        # (2) Разрешение (densenet121, weighted_bce).
        {"group": "2. Разрешение", "label": "224px",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224}, "loss": {"name": "weighted_bce"}})},
        {"group": "2. Разрешение", "label": "256px",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 256}, "loss": {"name": "weighted_bce"}})},
        # (3) Функция потерь (densenet121, 224px).
        {"group": "3. Loss", "label": "bce",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224}, "loss": {"name": "bce"}})},
        {"group": "3. Loss", "label": "weighted_bce",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224}, "loss": {"name": "weighted_bce"}})},
        {"group": "3. Loss", "label": "focal",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224}, "loss": {"name": "focal"}})},
        # (4) Аугментации (densenet121, 224px, weighted_bce).
        {"group": "4. Аугментации", "label": "aug_off",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224, "augment": False}, "loss": {"name": "weighted_bce"}})},
        {"group": "4. Аугментации", "label": "aug_on",
         "overrides": _deep_merge(dn121, {"data": {"image_size": 224, "augment": True}, "loss": {"name": "weighted_bce"}})},
    ]


def _config_key(cfg: dict) -> tuple:
    """Ключ уникальности конфига для кэша обучения."""
    return (
        cfg["model"]["name"],
        cfg["data"]["image_size"],
        cfg["data"].get("batch_size", 32),
        cfg["loss"]["name"],
        bool(cfg["data"].get("augment", True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    base_cfg = load_config(resolve_path("configs/base.yaml"))

    cache: dict[tuple, dict] = {}
    rows: list[dict] = []
    for spec in ablation_specs():
        cfg = _deep_merge(base_cfg, spec["overrides"])
        cfg["train"] = _deep_merge(cfg.get("train", {}), {"epochs": args.epochs})
        key = _config_key(cfg)

        if key not in cache:
            cfg["run_name"] = f"abl_{key[0]}_{key[1]}_{key[3]}_aug{int(key[4])}"
            print(f"\n########## TRAIN {cfg['run_name']} ##########")
            ckpt_path, _ = run_training(cfg, device=str(device))
            metrics = {}
            for tta in (False, True):
                y_true, y_score, _ = get_scores(ckpt_path, device, "test", tta=tta)
                pc = per_class_auroc(y_true, y_score)
                metrics[tta] = {
                    "macro": macro_auroc(y_true, y_score),
                    "hard": float(np.mean([pc[c] for c in HARD_CLASSES])),
                }
            cache[key] = {
                "arch": cfg["model"]["name"],
                "size": cfg["data"]["image_size"],
                "loss": cfg["loss"]["name"],
                "aug": bool(cfg["data"].get("augment", True)),
                "macro": metrics[False]["macro"],
                "hard": metrics[False]["hard"],
                "macro_tta": metrics[True]["macro"],
            }
        else:
            print(f"[cache] переиспользую результат для {key}")

        rows.append({"group": spec["group"], "label": spec["label"], **cache[key]})

    # Сводная таблица.
    lines = ["# Абляционное исследование\n", f"Эпох на прогон: {args.epochs}. "
             f"Уникальных обученных конфигов: {len(cache)} (общие конфиги кэшируются).\n"]
    lines.append("| Группа | Вариант | Arch | Size | Loss | Aug | macroAUROC | +TTA | hard-mean |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['group']} | {r['label']} | {r['arch']} | {r['size']} | {r['loss']} | "
            f"{r['aug']} | {r['macro']:.3f} | {r['macro_tta']:.3f} | {r['hard']:.3f} |"
        )
    lines.append("\n## Анализ трудных классов")
    lines.append(
        "Трудные классы (Infiltration, Pneumonia, Nodule) остаются основным резервом прироста. "
        "Колонка `hard-mean` показывает, как меняется качество на этих классах при смене "
        "архитектуры, разрешения и функции потерь. Абсолютные значения ниже финальных из-за "
        "короткого обучения (4 эпохи на прогон); в этой таблице важнее относительные тренды."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "ablations.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[ok] Абляции сохранены: {out}")


if __name__ == "__main__":
    main()
