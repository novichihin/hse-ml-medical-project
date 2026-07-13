"""Предобработка: ресайз изображений и построение бинарной матрицы меток.

Читает манифест из `data/download.py`, парсит CSV (колонка "Finding Labels"
вида "Cardiomegaly|Effusion" или "No Finding"), строит 14 бинарных колонок,
ресайзит изображения до заданного размера (кэш в `data/processed/images`) —
это кратно ускоряет обучение на MPS, т.к. исходные PNG имеют размер 1024x1024.

Использование:
    python -m data.preprocess --size 256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import PATHOLOGIES  # noqa: E402
from src.utils import resolve_path  # noqa: E402

RAW_DIR = resolve_path("data/raw")
PROCESSED_DIR = resolve_path("data/processed")
MANIFEST_PATH = RAW_DIR / "manifest.json"


def load_manifest() -> dict:
    """Читает data/raw/manifest.json с путями к скачанному датасету."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Манифест не найден: {MANIFEST_PATH}. Сначала запустите "
            "`python -m data.download`."
        )
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_label_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Разворачивает 'Finding Labels' в 14 бинарных колонок."""
    label_col = "Finding Labels"
    for pathology in PATHOLOGIES:
        df[pathology] = df[label_col].apply(
            lambda s: int(pathology in str(s).split("|"))
        )
    return df


def resize_images(
    df: pd.DataFrame, images_dir: Path, out_dir: Path, size: int
) -> pd.DataFrame:
    """Ресайзит изображения до size×size (grayscale) и кэширует в out_dir.

    Возвращает df только со снимками, которые реально удалось обработать.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[bool] = []
    for image_index in tqdm(df["Image Index"], desc=f"resize->{size}px"):
        src = images_dir / image_index
        dst = out_dir / image_index
        if not src.exists():
            kept.append(False)
            continue
        if dst.exists():
            kept.append(True)
            continue
        try:
            with Image.open(src) as img:
                img = img.convert("L").resize((size, size), Image.BILINEAR)
                img.save(dst)
            kept.append(True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] пропуск {image_index}: {exc}")
            kept.append(False)
    return df.loc[kept].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256, help="Размер стороны, px")
    args = parser.parse_args()

    manifest = load_manifest()
    csv_path = Path(manifest["csv"])
    images_dir = Path(manifest["images_dir"])

    df = pd.read_csv(csv_path)
    print(f"[ok] Загружен CSV: {len(df)} строк, колонки: {list(df.columns)[:6]}...")

    df = build_label_matrix(df)

    out_images = PROCESSED_DIR / "images"
    df = resize_images(df, images_dir, out_images, args.size)

    keep_cols = ["Image Index", "Patient ID", "View Position"] + PATHOLOGIES
    keep_cols = [c for c in keep_cols if c in df.columns]
    labels = df[keep_cols].copy()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PROCESSED_DIR / "labels.csv"
    labels.to_csv(out_csv, index=False)

    n_pos = labels[PATHOLOGIES].sum().sum()
    print(f"[ok] Обработано изображений: {len(labels)}")
    print(f"[ok] Метки сохранены: {out_csv}")
    print(f"[ok] Всего положительных меток: {int(n_pos)}")
    print(f"[ok] Изображения (размер {args.size}px): {out_images}")


if __name__ == "__main__":
    main()
