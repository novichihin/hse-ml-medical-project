"""Patient-wise разбиение выборки на train/val/test.

Критически важно: снимки одного пациента не должны попадать одновременно в
разные подвыборки (иначе — утечка и завышенные метрики). Разбиение делается
по `Patient ID`, после чего выполняется assert на отсутствие пересечений.

Использование:
    python -m src.split --train 0.7 --val 0.15 --test 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import PATHOLOGIES  # noqa: E402
from src.utils import resolve_path, set_seed  # noqa: E402

PROCESSED_DIR = resolve_path("data/processed")
SPLITS_DIR = resolve_path("data/splits")


def patient_wise_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит df по пациентам на train/val/test."""
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, (
        "Доли train/val/test должны в сумме давать 1.0"
    )

    rng = np.random.default_rng(seed)
    patients = df["Patient ID"].unique()
    rng.shuffle(patients)

    n = len(patients)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_ids = set(patients[:n_train])
    val_ids = set(patients[n_train : n_train + n_val])
    test_ids = set(patients[n_train + n_val :])

    train_df = df[df["Patient ID"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["Patient ID"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["Patient ID"].isin(test_ids)].reset_index(drop=True)

    return train_df, val_df, test_df


def assert_no_leakage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    """Проверяет отсутствие пересечения пациентов между подвыборками."""
    tr = set(train_df["Patient ID"])
    va = set(val_df["Patient ID"])
    te = set(test_df["Patient ID"])
    assert tr.isdisjoint(va), "Утечка: пациенты пересекаются train/val!"
    assert tr.isdisjoint(te), "Утечка: пациенты пересекаются train/test!"
    assert va.isdisjoint(te), "Утечка: пациенты пересекаются val/test!"
    print("[ok] Проверка утечки пройдена: пациенты не пересекаются.")


def print_distribution(name: str, df: pd.DataFrame) -> None:
    """Кратко печатает число снимков/пациентов и топ-3 класса в сплите."""
    n_imgs = len(df)
    n_pat = df["Patient ID"].nunique()
    pos = df[PATHOLOGIES].sum().to_dict()
    print(f"  {name:5s}: {n_imgs:5d} снимков, {n_pat:5d} пациентов")
    top = sorted(pos.items(), key=lambda x: -x[1])[:3]
    top_str = ", ".join(f"{k}={int(v)}" for k, v in top)
    print(f"         топ классов: {top_str}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    labels_csv = PROCESSED_DIR / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"Не найден {labels_csv}. Сначала: `python -m data.preprocess`."
        )

    df = pd.read_csv(labels_csv)
    train_df, val_df, test_df = patient_wise_split(
        df, args.train, args.val, args.test, args.seed
    )
    assert_no_leakage(train_df, val_df, test_df)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)

    print(f"[ok] Сплиты сохранены в {SPLITS_DIR} (seed={args.seed}):")
    print_distribution("train", train_df)
    print_distribution("val", val_df)
    print_distribution("test", test_df)


if __name__ == "__main__":
    main()
