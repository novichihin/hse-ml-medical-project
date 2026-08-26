"""Сквозная проверка артефактов современных моделей."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.constants import IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES
from src.dataset import build_transforms
from src.evaluate import load_checkpoint
from src.gradcam import compute_gradcam
from src.model_zoo import ModelSpec, selected_specs
from src.utils import resolve_path

STATUS_START = "<!-- MODEL_PIPELINE_STATUS_START -->"
STATUS_END = "<!-- MODEL_PIPELINE_STATUS_END -->"


def _cache_status(path: Path, split: str) -> tuple[bool, str]:
    if not path.exists():
        return False, f"нет кэша {split}"
    expected = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))["Image Index"]
    with np.load(path, allow_pickle=True) as data:
        required = {"cache_signature", "y_true", "y_score", "thresholds", "image_index"}
        if not required.issubset(data.files):
            return False, f"неполный кэш {split}"
        valid = (
            data["y_true"].shape == (len(expected), len(PATHOLOGIES))
            and data["y_score"].shape == (len(expected), len(PATHOLOGIES))
            and data["thresholds"].shape == (len(PATHOLOGIES),)
            and np.array_equal(data["image_index"].astype(str), expected.astype(str))
            and np.isfinite(data["y_score"]).all()
        )
    return valid, "" if valid else f"некорректный кэш {split}"


def _gradcam_status(model, ckpt: dict) -> tuple[bool, str]:
    test_df = pd.read_csv(resolve_path("data/splits/test.csv"))
    image_path = resolve_path("data/processed/images") / test_df.iloc[0]["Image Index"]
    image = np.array(Image.open(image_path).convert("L"))
    image = np.stack([image, image, image], axis=-1)
    normalization = ckpt.get("normalization", {})
    mean = normalization.get("mean", IMAGENET_MEAN)
    std = normalization.get("std", IMAGENET_STD)
    tensor = build_transforms(
        ckpt["image_size"], train=False, mean=mean, std=std
    )(image=image)["image"]
    with torch.no_grad():
        class_idx = int(model(tensor.unsqueeze(0)).argmax(dim=1).item())
    heatmap = compute_gradcam(
        model,
        ckpt["arch"],
        tensor,
        class_idx,
        torch.device("cpu"),
    )
    valid = bool(np.isfinite(heatmap).all() and float(heatmap.max()) > 0.0)
    return valid, "" if valid else "пустая Grad-CAM"


def verify_modern_models(check_gradcam: bool = True) -> list[dict]:
    """Проверяет чекпойнты, кэши, ансамбль, отчёт и веб-данные."""
    cache_dir = resolve_path("logs/ensemble_cache")
    study_path = cache_dir / "ensemble_study.json"
    demo_path = resolve_path("webdemo/data/ensemble_demo_data.json")
    report_path = resolve_path("reports/ensemble_study.md")
    study = json.loads(study_path.read_text(encoding="utf-8")) if study_path.exists() else {}
    demo = json.loads(demo_path.read_text(encoding="utf-8")) if demo_path.exists() else {}
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    study_models = set(study.get("models", []))
    demo_models = {item["name"] for item in demo.get("models", [])}

    rows = []
    modern_specs: list[ModelSpec] = [spec for spec in selected_specs() if spec.year >= 2025]
    for spec in modern_specs:
        checkpoint = resolve_path(spec.checkpoint_path)
        name = checkpoint.stem
        errors: list[str] = []
        checkpoint_ok = checkpoint.exists()
        model_ok = False
        gradcam_ok = not check_gradcam
        ckpt = None
        model = None

        if checkpoint_ok:
            try:
                model, ckpt = load_checkpoint(checkpoint, torch.device("cpu"))
                expected_kwargs = dict(spec.model_kwargs)
                saved_kwargs = dict(ckpt.get("model_kwargs") or {})
                normalization = ckpt.get("normalization") or {}
                normalization_ok = not expected_kwargs or (
                    len(normalization.get("mean", [])) == 3
                    and len(normalization.get("std", [])) == 3
                )
                model_ok = (
                    ckpt.get("arch") == spec.timm_name
                    and ckpt.get("num_classes") == len(PATHOLOGIES)
                    and len(ckpt.get("thresholds", [])) == len(PATHOLOGIES)
                    and saved_kwargs == expected_kwargs
                    and normalization_ok
                )
                if not model_ok:
                    errors.append("метаданные чекпойнта")
            except Exception as error:
                errors.append(f"загрузка: {error}")
        else:
            errors.append("нет чекпойнта")

        val_ok, val_error = _cache_status(cache_dir / f"{name}_val.npz", "val")
        test_ok, test_error = _cache_status(cache_dir / f"{name}_test.npz", "test")
        errors.extend(value for value in (val_error, test_error) if value)

        if check_gradcam and model_ok and model is not None and ckpt is not None:
            try:
                gradcam_ok, gradcam_error = _gradcam_status(model, ckpt)
                if gradcam_error:
                    errors.append(gradcam_error)
            except Exception as error:
                errors.append(f"Grad-CAM: {error}")

        ensemble_ok = name in study_models
        report_web_ok = name in report and name in demo_models
        if not ensemble_ok:
            errors.append("нет в ансамбле")
        if not report_web_ok:
            errors.append("нет в отчёте или веб-данных")

        rows.append(
            {
                "name": name,
                "checkpoint": checkpoint_ok,
                "model": model_ok,
                "val": val_ok,
                "test": test_ok,
                "ensemble": ensemble_ok,
                "gradcam": gradcam_ok,
                "report_web": report_web_ok,
                "errors": errors,
            }
        )
    return rows


def render_status_table(rows: list[dict]) -> str:
    """Формирует Markdown-таблицу статусов."""
    lines = [
        "## Сквозная проверка современных моделей",
        "",
        "| Модель | Чекпойнт | Загрузка | Val | Test | Ансамбль | Grad-CAM | Отчёт и веб |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            row["checkpoint"],
            row["model"],
            row["val"],
            row["test"],
            row["ensemble"],
            row["gradcam"],
            row["report_web"],
        ]
        marks = ["пройдено" if value else "ошибка" for value in values]
        lines.append(f"| `{row['name']}` | " + " | ".join(marks) + " |")
    lines.extend(
        [
            "",
            "Статусы сформированы автоматически из чекпойнтов, полных кэшей `val/test`, "
            "ансамблевого JSON, веб-данных и Grad-CAM на реальном тестовом снимке.",
        ]
    )
    return "\n".join(lines)


def update_report_status(path: Path, rows: list[dict]) -> None:
    """Обновляет секцию проверки в техническом отчёте."""
    text = path.read_text(encoding="utf-8")
    section = f"{STATUS_START}\n{render_status_table(rows)}\n{STATUS_END}\n\n"
    if STATUS_START in text and STATUS_END in text:
        start = text.index(STATUS_START)
        end = text.index(STATUS_END) + len(STATUS_END)
        text = text[:start] + section.rstrip() + text[end:]
    else:
        marker = "## Вывод"
        text = text.replace(marker, section + marker, 1)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gradcam",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--update-report", action="store_true")
    args = parser.parse_args()
    rows = verify_modern_models(check_gradcam=args.gradcam)
    print(render_status_table(rows))
    if args.update_report:
        update_report_status(resolve_path("reports/ensemble_study.md"), rows)
    failed = [row for row in rows if row["errors"]]
    if failed:
        details = "; ".join(
            f"{row['name']}: {', '.join(row['errors'])}" for row in failed
        )
        raise SystemExit("Сквозная проверка не пройдена: " + details)


if __name__ == "__main__":
    main()
