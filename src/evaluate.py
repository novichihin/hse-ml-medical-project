"""Оценка модели(ей) на тестовой выборке со строгой методологией.

- per-class + macro AUROC с бутстрэп-CI (95%);
- PR-AUC (average precision);
- F1 / sensitivity / specificity при порогах, подобранных по валидации;
- сравнительная таблица: контрольная и улучшенная модели, справка CheXNet,
  ΔAUROC с доверительным интервалом.

Использование:
    # Одиночная модель.
    python -m src.evaluate --checkpoint models/baseline_densenet121.pt
    # Сравнение контрольной и улучшенной моделей.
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
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATHOLOGIES,
)
from src.dataset import ChestXrayDataset, build_transforms
from src.engine import collect_predictions
from src.metrics import (
    bootstrap_auroc_ci,
    bootstrap_delta_ci,
    classification_metrics,
    macro_auroc,
    macro_ap,
    multilabel_summary_metrics,
    per_class_ap,
    per_class_auroc,
    per_class_confusion,
)
from src.model import build_model
from src.utils import get_device, resolve_path

REPORTS_DIR = resolve_path("reports")


def _fmt(value: float, digits: int = 3) -> str:
    """Форматирует число для Markdown-таблиц, корректно показывая NaN."""
    if value is None or np.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def _thresholds_from_ckpt(ckpt: dict) -> np.ndarray:
    return np.array(ckpt.get("thresholds", [0.5] * len(PATHOLOGIES)), dtype=float)


def _ci_or_point(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int
) -> dict[str, tuple[float, float, float]]:
    """Возвращает точечную оценку AUROC и опциональные bootstrap-CI."""
    if n_boot > 0:
        return bootstrap_auroc_ci(y_true, y_score, n_boot=n_boot)

    result: dict[str, tuple[float, float, float]] = {
        "macro": (macro_auroc(y_true, y_score), float("nan"), float("nan"))
    }
    for cls, value in per_class_auroc(y_true, y_score).items():
        result[cls] = (value, float("nan"), float("nan"))
    return result


def _write_per_class_artifacts(
    run_name: str,
    split: str,
    tta: bool,
    ci: dict[str, tuple[float, float, float]],
    ap: dict[str, float],
    clf: dict[str, dict[str, float]],
) -> None:
    """Сохраняет поклассовые precision/recall/F1 и confusion matrix."""
    artifact_id = f"{run_name}_{split}{'_tta' if tta else ''}"
    rows = []
    for cls in PATHOLOGIES:
        point, lo, hi = ci[cls]
        row = {
            "class": cls,
            "auroc": point,
            "auroc_ci_low": lo,
            "auroc_ci_high": hi,
            "pr_auc": ap[cls],
            **clf[cls],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / f"per_class_{artifact_id}.csv"
    df.to_csv(csv_path, index=False)

    cm_path = REPORTS_DIR / f"confusion_{artifact_id}.csv"
    df[["class", "tp", "fp", "tn", "fn"]].to_csv(cm_path, index=False)

    lines = [f"# Поклассовые метрики: `{run_name}` ({split}, TTA={tta})\n"]
    lines.append("| Класс | Поддержка | Precision | Recall | F1 | AUROC | PR-AUC | TP | FP | TN | FN |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['class']} | {row['support']} | {_fmt(row['precision'])} | "
            f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {_fmt(row['auroc'])} | "
            f"{_fmt(row['pr_auc'])} | {row['tp']} | {row['fp']} | "
            f"{row['tn']} | {row['fn']} |"
        )
    md_path = REPORTS_DIR / f"per_class_{artifact_id}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")


def load_checkpoint(path: str | Path, device: torch.device):
    """Загружает чекпойнт и восстанавливает модель."""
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


def build_eval_loader(
    image_size: int,
    batch_size: int,
    split: str,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
) -> DataLoader:
    df = pd.read_csv(resolve_path(f"data/splits/{split}.csv"))
    images_dir = resolve_path("data/processed/images")
    ds = ChestXrayDataset(
        df,
        images_dir,
        build_transforms(image_size, train=False, mean=mean, std=std),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def get_scores(
    ckpt_path: str | Path, device: torch.device, split: str, tta: bool
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Возвращает (y_true, y_score, ckpt) для указанного чекпойнта и сплита."""
    model, ckpt = load_checkpoint(ckpt_path, device)
    image_size = ckpt["image_size"]
    normalization = ckpt.get("normalization", {})
    loader = build_eval_loader(
        image_size,
        batch_size=32,
        split=split,
        mean=normalization.get("mean", IMAGENET_MEAN),
        std=normalization.get("std", IMAGENET_STD),
    )
    y_true, y_score = collect_predictions(model, loader, device, tta=tta)
    return y_true, y_score, ckpt


def evaluate_arrays(
    run_name: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray,
    split: str,
    tta: bool,
    n_boot: int,
    ckpt: dict | None = None,
    write_artifacts: bool = True,
    verbose: bool = True,
) -> dict:
    """Полная оценка массива предсказаний; общий путь для модели и ансамбля."""
    ci = _ci_or_point(y_true, y_score, n_boot=n_boot)
    ap = per_class_ap(y_true, y_score)
    clf = classification_metrics(y_true, y_score, thresholds)
    confusion = per_class_confusion(y_true, y_score, thresholds)
    summary = multilabel_summary_metrics(y_true, y_score, thresholds)

    macro_point, macro_lo, macro_hi = ci["macro"]
    hard = np.mean([ci[c][0] for c in HARD_CLASSES])

    if verbose:
        print(f"\n=== {run_name} ({split}, tta={tta}) ===")
        print(
            f"macro-AUROC={_fmt(summary['auroc_macro'])} | "
            f"micro-AUROC={_fmt(summary['auroc_micro'])} | "
            f"macro-F1={_fmt(summary['f1_macro'])} | "
            f"micro-F1={_fmt(summary['f1_micro'])}"
        )
        print(f"{'Класс':<20}{'AUROC':>8}{'95% CI':>18}{'PR-AUC':>9}{'F1':>8}")
        for cls in PATHOLOGIES:
            point, lo, hi = ci[cls]
            ci_text = f"[{_fmt(lo)},{_fmt(hi)}]" if n_boot > 0 else "[—,—]"
            print(
                f"{cls:<20}{point:>8.3f}  {ci_text:>16}"
                f"{ap[cls]:>9.3f}{clf[cls]['f1']:>8.3f}"
            )
        print("-" * 72)
        ci_text = f"[{_fmt(macro_lo)},{_fmt(macro_hi)}]" if n_boot > 0 else "[—,—]"
        print(
            f"{'macro-AUROC':<20}{macro_point:>8.3f}  {ci_text:>16}"
            f"{macro_ap(y_true, y_score):>9.3f}"
        )
        print(f"{'hard-classes mean':<20}{hard:>8.3f}")

    result = {
        "run_name": run_name,
        "arch": (ckpt or {}).get("arch", "ансамбль"),
        "image_size": (ckpt or {}).get("image_size"),
        "split": split,
        "tta": tta,
        "n_boot": n_boot,
        "summary": summary,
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
                "confusion": confusion[cls],
            }
            for cls in PATHOLOGIES
        },
    }

    if write_artifacts:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        artifact_id = f"{run_name}_{split}{'_tta' if tta else ''}"
        out = REPORTS_DIR / f"eval_{artifact_id}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        _write_per_class_artifacts(run_name, split, tta, ci, ap, clf)
        if verbose:
            print(f"[ok] Результаты сохранены: {out}")
    return result


def evaluate_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    split: str,
    tta: bool,
    n_boot: int,
    write_artifacts: bool = True,
    verbose: bool = True,
) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Оценивает один чекпойнт и возвращает результат вместе с предсказаниями."""
    y_true, y_score, ckpt = get_scores(ckpt_path, device, split, tta)
    run_name = Path(ckpt_path).stem
    thresholds = _thresholds_from_ckpt(ckpt)
    result = evaluate_arrays(
        run_name,
        y_true,
        y_score,
        thresholds,
        split,
        tta,
        n_boot,
        ckpt=ckpt,
        write_artifacts=write_artifacts,
        verbose=verbose,
    )
    return result, y_true, y_score, ckpt


def evaluate_single(
    ckpt_path: str | Path, device: torch.device, split: str, tta: bool, n_boot: int
) -> dict:
    """Полная оценка одной модели; печать таблицы и сохранение JSON/Markdown/CSV."""
    result, _, _, _ = evaluate_checkpoint(
        ckpt_path, device, split, tta, n_boot, write_artifacts=True, verbose=True
    )
    return result


def compare_models(
    baseline_ckpt: str,
    improved_ckpt: str,
    device: torch.device,
    split: str,
    tta: bool,
    n_boot: int,
) -> None:
    """Сравнивает контрольную и улучшенную модели со справкой CheXNet."""
    yt_b, ys_b, ckpt_b = get_scores(baseline_ckpt, device, split, tta)
    yt_i, ys_i, ckpt_i = get_scores(improved_ckpt, device, split, tta)
    # y_true идентичен (тот же test.csv, shuffle=False).
    y_true = yt_b

    ci_b = _ci_or_point(y_true, ys_b, n_boot=n_boot)
    ci_i = _ci_or_point(y_true, ys_i, n_boot=n_boot)
    summary_b = multilabel_summary_metrics(y_true, ys_b, _thresholds_from_ckpt(ckpt_b))
    summary_i = multilabel_summary_metrics(y_true, ys_i, _thresholds_from_ckpt(ckpt_i))
    if n_boot > 0:
        delta, d_lo, d_hi, p_like = bootstrap_delta_ci(
            y_true, ys_i, ys_b, n_boot=n_boot
        )
    else:
        delta = macro_auroc(y_true, ys_i) - macro_auroc(y_true, ys_b)
        d_lo = d_hi = p_like = float("nan")

    name_b = Path(baseline_ckpt).stem
    name_i = Path(improved_ckpt).stem

    lines: list[str] = []
    lines.append(f"# Сравнительная таблица метрик ({split})\n")
    lines.append(f"- Базовая модель: `{name_b}`  |  Улучшенная модель: `{name_i}`")
    lines.append(f"- TTA: {tta}  |  Бутстрэп-ресэмплов: {n_boot}\n")
    lines.append("## Сводные multi-label метрики")
    lines.append(
        "Доля верных ответов показана в двух вариантах: `полное совпадение` — "
        "совпадение всех 14 меток на снимке, `по меткам` — средняя точность по "
        "отдельным бинарным меткам."
    )
    lines.append("")
    lines.append(
        "| Модель | Доля полных совпадений | Доля верных меток | Precision macro | Precision micro | "
        "Recall macro | Recall micro | F1 macro | F1 micro | AUROC macro | "
        "AUROC micro | PR-AUC macro | PR-AUC micro |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, summary in ((name_b, summary_b), (name_i, summary_i)):
        lines.append(
            f"| `{name}` | {_fmt(summary['exact_match_accuracy'])} | "
            f"{_fmt(summary['label_accuracy'])} | {_fmt(summary['precision_macro'])} | "
            f"{_fmt(summary['precision_micro'])} | {_fmt(summary['recall_macro'])} | "
            f"{_fmt(summary['recall_micro'])} | {_fmt(summary['f1_macro'])} | "
            f"{_fmt(summary['f1_micro'])} | {_fmt(summary['auroc_macro'])} | "
            f"{_fmt(summary['auroc_micro'])} | {_fmt(summary['pr_auc_macro'])} | "
            f"{_fmt(summary['pr_auc_micro'])} |"
        )
    lines.append("")
    lines.append("## AUROC по классам")
    lines.append("| Класс | CheXNet (2017, справка) | Контрольная модель (AUROC) | Улучшенная модель (AUROC) | Δ |")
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
        f"| Среднее по трудным классам | — | {hard_b:.3f} | {hard_i:.3f} | {hard_i - hard_b:+.3f} |"
    )
    lines.append("")
    lines.append("## Статистическая значимость превосходства")
    if n_boot > 0:
        lines.append(
            f"- ΔmacroAUROC (улучшенная − baseline) = **{delta:+.4f}**, "
            f"95% CI = [{d_lo:+.4f}, {d_hi:+.4f}]."
        )
        significant = d_lo > 0
        lines.append(
            f"- Доля бутстрэп-сэмплов без превосходства (p-like) = {p_like:.3f}."
        )
        lines.append(
            f"- Вывод: улучшение "
            f"{'СТАТИСТИЧЕСКИ ЗНАЧИМО' if significant else 'НЕ значимо'} "
            f"(нижняя граница CI {'>' if significant else '≤'} 0)."
        )
    else:
        lines.append(f"- ΔmacroAUROC (улучшенная − baseline) = **{delta:+.4f}**.")
        lines.append("- Bootstrap-CI отключён (`--n-boot 0`).")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "metrics_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[ok] Сравнительная таблица сохранена: {out}")


def _summary_row(result: dict) -> dict[str, float | str | int | None]:
    summary = result["summary"]
    return {
        "run_name": result["run_name"],
        "arch": result.get("arch"),
        "image_size": result.get("image_size"),
        "exact_match_accuracy": summary["exact_match_accuracy"],
        "label_accuracy": summary["label_accuracy"],
        "precision_macro": summary["precision_macro"],
        "precision_micro": summary["precision_micro"],
        "recall_macro": summary["recall_macro"],
        "recall_micro": summary["recall_micro"],
        "f1_macro": summary["f1_macro"],
        "f1_micro": summary["f1_micro"],
        "auroc_macro": summary["auroc_macro"],
        "auroc_micro": summary["auroc_micro"],
        "pr_auc_macro": summary["pr_auc_macro"],
        "pr_auc_micro": summary["pr_auc_micro"],
        "hard_mean_auroc": result["hard_mean_auroc"],
    }


def _write_model_comparison(
    results: list[dict],
    split: str,
    tta: bool,
    n_boot: int,
    sort_by: str,
) -> None:
    """Сохраняет единую таблицу: строки — модели, столбцы — метрики."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [_summary_row(r) for r in results]
    df = pd.DataFrame(rows)
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False, na_position="last")

    csv_path = REPORTS_DIR / "model_comparison.csv"
    df.to_csv(csv_path, index=False)

    lines = [f"# Сводная таблица моделей ({split})\n"]
    lines.append(f"- TTA: {tta}")
    lines.append(f"- Бутстрэп-ресэмплов для AUROC-CI в поклассовых файлах: {n_boot}")
    lines.append(f"- Сортировка: `{sort_by}`")
    lines.append(
        "- Задача multi-label: `доля полных совпадений` — совпадение всех 14 меток, "
        "`доля верных меток` — средняя доля верных бинарных меток."
    )
    lines.append("")
    lines.append(
        "| Модель | Архитектура | Вход | Доля полных совпадений | Доля верных меток | "
        "Precision macro | Precision micro | Recall macro | Recall micro | "
        "F1 macro | F1 micro | AUROC macro | "
        "AUROC micro | PR-AUC macro | PR-AUC micro |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in df.iterrows():
        lines.append(
            f"| `{row['run_name']}` | `{row['arch']}` | {row['image_size'] or '—'} | "
            f"{_fmt(row['exact_match_accuracy'])} | {_fmt(row['label_accuracy'])} | "
            f"{_fmt(row['precision_macro'])} | {_fmt(row['precision_micro'])} | "
            f"{_fmt(row['recall_macro'])} | {_fmt(row['recall_micro'])} | "
            f"{_fmt(row['f1_macro'])} | {_fmt(row['f1_micro'])} | "
            f"{_fmt(row['auroc_macro'])} | {_fmt(row['auroc_micro'])} | "
            f"{_fmt(row['pr_auc_macro'])} | {_fmt(row['pr_auc_micro'])} |"
        )

    md_path = REPORTS_DIR / "model_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] Сводная таблица моделей сохранена: {md_path}")
    print(f"[ok] CSV: {csv_path}")


def evaluate_ensemble(
    ckpt_paths: list[str | Path],
    device: torch.device,
    split: str,
    tta: bool,
    n_boot: int,
    verbose: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Ансамбль с усреднением sigmoid-вероятностей моделей."""
    if len(ckpt_paths) < 2:
        raise ValueError("Для ансамбля нужно минимум два чекпойнта.")

    scores: list[np.ndarray] = []
    thresholds: list[np.ndarray] = []
    y_true_ref: np.ndarray | None = None
    names: list[str] = []

    for path in ckpt_paths:
        y_true, y_score, ckpt = get_scores(path, device, split, tta)
        if y_true_ref is None:
            y_true_ref = y_true
        elif not np.array_equal(y_true_ref, y_true):
            raise ValueError("Ансамбль требует одинакового split и порядка примеров.")
        scores.append(y_score)
        thresholds.append(_thresholds_from_ckpt(ckpt))
        names.append(Path(path).stem)

    assert y_true_ref is not None
    mean_score = np.mean(np.stack(scores, axis=0), axis=0)
    mean_thresholds = np.mean(np.stack(thresholds, axis=0), axis=0)
    run_name = "ensemble_mean_" + "_".join(names[:3])
    if len(names) > 3:
        run_name += f"_plus{len(names) - 3}"

    ckpt_meta = {
        "arch": f"усредняющий ансамбль ({len(names)} моделей)",
        "image_size": "разные",
        "members": names,
    }
    result = evaluate_arrays(
        run_name,
        y_true_ref,
        mean_score,
        mean_thresholds,
        split,
        tta,
        n_boot,
        ckpt=ckpt_meta,
        write_artifacts=True,
        verbose=verbose,
    )
    result["ensemble_members"] = names
    return result, y_true_ref, mean_score, ckpt_meta


def compare_checkpoints(
    ckpt_paths: list[str | Path],
    device: torch.device,
    split: str,
    tta: bool,
    n_boot: int,
    sort_by: str,
    ensemble_ckpts: list[str | Path] | None = None,
) -> list[dict]:
    """Оценивает несколько чекпойнтов и строит единую summary-таблицу."""
    results: list[dict] = []
    for ckpt_path in ckpt_paths:
        result, _, _, _ = evaluate_checkpoint(
            ckpt_path,
            device,
            split,
            tta,
            n_boot,
            write_artifacts=True,
            verbose=False,
        )
        results.append(result)
        print(
            f"[eval] {result['run_name']}: "
            f"macro-AUROC={_fmt(result['summary']['auroc_macro'])}, "
            f"macro-F1={_fmt(result['summary']['f1_macro'])}"
        )

    if ensemble_ckpts:
        result, _, _, _ = evaluate_ensemble(
            ensemble_ckpts, device, split, tta, n_boot, verbose=False
        )
        results.append(result)
        print(
            f"[eval] {result['run_name']}: "
            f"macro-AUROC={_fmt(result['summary']['auroc_macro'])}, "
            f"macro-F1={_fmt(result['summary']['f1_macro'])}"
        )

    _write_model_comparison(results, split, tta, n_boot, sort_by)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Оценить одну модель")
    parser.add_argument("--checkpoints", nargs="+", help="Оценить несколько моделей")
    parser.add_argument("--baseline", help="Чекпойнт baseline для сравнения")
    parser.add_argument("--improved", help="Чекпойнт improved для сравнения")
    parser.add_argument(
        "--ensemble-checkpoints",
        nargs="+",
        help="Чекпойнты для ансамбля с усреднением вероятностей",
    )
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--sort-by", default="auroc_macro")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)

    if args.checkpoints:
        compare_checkpoints(
            args.checkpoints,
            device,
            args.split,
            args.tta,
            args.n_boot,
            args.sort_by,
            ensemble_ckpts=args.ensemble_checkpoints,
        )
    elif args.baseline and args.improved:
        compare_models(
            args.baseline, args.improved, device, args.split, args.tta, args.n_boot
        )
    elif args.checkpoint:
        evaluate_single(args.checkpoint, device, args.split, args.tta, args.n_boot)
    else:
        parser.error("Укажите --checkpoint, --checkpoints либо пару --baseline/--improved.")


if __name__ == "__main__":
    main()
