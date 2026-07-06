"""Оценка модели(ей) на тестовой выборке со строгой методологией.

- per-class + macro AUROC с бутстрэп-CI (95%);
- PR-AUC (average precision);
- F1 / sensitivity / specificity при порогах, подобранных по валидации;
- сравнительная таблица: улучшенная модель vs собственный baseline vs
  литература (CheXNet), включая ΔAUROC с CI и оценкой значимости.

Использование:
    # одиночная модель
    python -m src.evaluate --checkpoint models/baseline_densenet121.pt
    # сравнение baseline vs improved (главная таблица проекта)
    python -m src.evaluate --baseline models/baseline_densenet121.pt \\
        --improved models/improved_densenet169.pt --tta --n-boot 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.constants import (
    CHEXNET_BASELINE_AUROC,
    CHEXNET_MACRO_AUROC,
    HARD_CLASSES,
    PATHOLOGIES,
)
from src.dataset import ChestXrayDataset, build_transforms
from src.engine import collect_predictions
from src.metrics import (
    bootstrap_auroc_ci,
    bootstrap_delta_ci,
    classification_metrics,
    macro_ap,
    per_class_ap,
    tune_thresholds,
)
from src.model import build_model
from src.utils import get_device, resolve_path

REPORTS_DIR = resolve_path("reports")


def load_checkpoint(path: str | Path, device: torch.device):
    """Загружает чекпойнт и восстанавливает модель."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def build_eval_loader(image_size: int, batch_size: int, split: str) -> DataLoader:
    df = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))
    images_dir = resolve_path("data/processed/images")
    ds = ChestXrayDataset(df, images_dir, build_transforms(image_size, train=False))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)


def get_scores(
    ckpt_path: str | Path, device: torch.device, split: str, tta: bool
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Возвращает (y_true, y_score, ckpt) для указанного чекпойнта и сплита."""
    model, ckpt = load_checkpoint(ckpt_path, device)
    image_size = ckpt["image_size"]
    loader = build_eval_loader(image_size, batch_size=32, split=split)
    y_true, y_score = collect_predictions(model, loader, device, tta=tta)
    return y_true, y_score, ckpt


def evaluate_single(
    ckpt_path: str | Path, device: torch.device, split: str, tta: bool, n_boot: int
) -> dict:
    """Полная оценка одной модели; печать таблицы и сохранение JSON."""
    y_true, y_score, ckpt = get_scores(ckpt_path, device, split, tta)
    run_name = Path(ckpt_path).stem

    ci = bootstrap_auroc_ci(y_true, y_score, n_boot=n_boot)
    ap = per_class_ap(y_true, y_score)
    thresholds = np.array(ckpt.get("thresholds", [0.5] * len(PATHOLOGIES)))
    clf = classification_metrics(y_true, y_score, thresholds)

    macro_point, macro_lo, macro_hi = ci["macro"]
    print(f"\n=== {run_name} ({split}, tta={tta}) ===")
    print(f"{'Класс':<20}{'AUROC':>8}{'95% CI':>18}{'PR-AUC':>9}{'CheXNet':>9}")
    for cls in PATHOLOGIES:
        point, lo, hi = ci[cls]
        base = CHEXNET_BASELINE_AUROC[cls]
        print(
            f"{cls:<20}{point:>8.3f}  [{lo:.3f},{hi:.3f}]{ap[cls]:>9.3f}{base:>9.3f}"
        )
    print("-" * 64)
    print(
        f"{'macro-AUROC':<20}{macro_point:>8.3f}  [{macro_lo:.3f},{macro_hi:.3f}]"
        f"{macro_ap(y_true, y_score):>9.3f}{CHEXNET_MACRO_AUROC:>9.3f}"
    )
    hard = np.mean([ci[c][0] for c in HARD_CLASSES])
    print(f"{'hard-classes mean':<20}{hard:>8.3f}")

    result = {
        "run_name": run_name,
        "split": split,
        "tta": tta,
        "macro_auroc": macro_point,
        "macro_auroc_ci": [macro_lo, macro_hi],
        "macro_ap": macro_ap(y_true, y_score),
        "hard_mean_auroc": float(hard),
        "per_class": {
            cls: {
                "auroc": ci[cls][0],
                "ci": [ci[cls][1], ci[cls][2]],
                "ap": ap[cls],
                "chexnet": CHEXNET_BASELINE_AUROC[cls],
                **clf[cls],
            }
            for cls in PATHOLOGIES
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"eval_{run_name}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[ok] Результаты сохранены: {out}")
    return result


def compare_models(
    baseline_ckpt: str,
    improved_ckpt: str,
    device: torch.device,
    split: str,
    tta: bool,
    n_boot: int,
) -> None:
    """Строит главную сравнительную таблицу improved vs baseline vs CheXNet."""
    yt_b, ys_b, ckpt_b = get_scores(baseline_ckpt, device, split, tta)
    yt_i, ys_i, ckpt_i = get_scores(improved_ckpt, device, split, tta)
    # y_true идентичен (тот же test.csv, shuffle=False).
    y_true = yt_b

    ci_b = bootstrap_auroc_ci(y_true, ys_b, n_boot=n_boot)
    ci_i = bootstrap_auroc_ci(y_true, ys_i, n_boot=n_boot)
    delta, d_lo, d_hi, p_like = bootstrap_delta_ci(y_true, ys_i, ys_b, n_boot=n_boot)

    name_b = Path(baseline_ckpt).stem
    name_i = Path(improved_ckpt).stem

    lines: list[str] = []
    lines.append("# Сравнительная таблица метрик (test)\n")
    lines.append(f"- Baseline: `{name_b}`  |  Improved: `{name_i}`")
    lines.append(f"- TTA: {tta}  |  Bootstrap resamples: {n_boot}\n")
    lines.append("| Класс | CheXNet | Baseline (AUROC) | Improved (AUROC) | Δ (Imp−Base) |")
    lines.append("|---|---|---|---|---|")
    for cls in PATHOLOGIES:
        b = ci_b[cls][0]
        i = ci_i[cls][0]
        mark = " ⭐" if cls in HARD_CLASSES else ""
        lines.append(
            f"| {cls}{mark} | {CHEXNET_BASELINE_AUROC[cls]:.3f} | "
            f"{b:.3f} [{ci_b[cls][1]:.3f},{ci_b[cls][2]:.3f}] | "
            f"{i:.3f} [{ci_i[cls][1]:.3f},{ci_i[cls][2]:.3f}] | {i - b:+.3f} |"
        )
    mb = ci_b["macro"]
    mi = ci_i["macro"]
    lines.append(
        f"| **macro-AUROC** | {CHEXNET_MACRO_AUROC:.3f} | "
        f"**{mb[0]:.3f}** [{mb[1]:.3f},{mb[2]:.3f}] | "
        f"**{mi[0]:.3f}** [{mi[1]:.3f},{mi[2]:.3f}] | **{mi[0] - mb[0]:+.3f}** |"
    )
    hard_b = np.mean([ci_b[c][0] for c in HARD_CLASSES])
    hard_i = np.mean([ci_i[c][0] for c in HARD_CLASSES])
    lines.append(
        f"| hard-classes mean | — | {hard_b:.3f} | {hard_i:.3f} | {hard_i - hard_b:+.3f} |"
    )
    lines.append("")
    lines.append("## Статистическая значимость превосходства")
    lines.append(
        f"- ΔmacroAUROC (improved − baseline) = **{delta:+.4f}**, "
        f"95% CI = [{d_lo:+.4f}, {d_hi:+.4f}]."
    )
    significant = d_lo > 0
    lines.append(
        f"- Доля бутстрэп-сэмплов без превосходства (p-like) = {p_like:.3f}."
    )
    lines.append(
        f"- Вывод: улучшение {'СТАТИСТИЧЕСКИ ЗНАЧИМО' if significant else 'НЕ значимо'} "
        f"(нижняя граница CI {'>' if significant else '≤'} 0)."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "metrics_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[ok] Сравнительная таблица сохранена: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Оценить одну модель")
    parser.add_argument("--baseline", help="Чекпойнт baseline для сравнения")
    parser.add_argument("--improved", help="Чекпойнт improved для сравнения")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)

    if args.baseline and args.improved:
        compare_models(
            args.baseline, args.improved, device, args.split, args.tta, args.n_boot
        )
    elif args.checkpoint:
        evaluate_single(args.checkpoint, device, args.split, args.tta, args.n_boot)
    else:
        parser.error("Укажите --checkpoint либо пару --baseline/--improved.")


if __name__ == "__main__":
    main()
