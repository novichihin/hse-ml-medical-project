"""Загрузка подвыборки NIH ChestX-ray14 (Kaggle `nih-chest-xrays/sample`).

Датасет: 5606 фронтальных рентгенограмм (~4 GB), метки по 14 патологиям,
Patient ID (позволяет честный patient-wise split).

Скрипт скачивает данные через kagglehub, находит CSV с метками и папку с
изображениями и сохраняет манифест `data/raw/manifest.json`, чтобы не
копировать ~4 GB (последующие шаги читают данные по путям из манифеста).

Требуется аутентификация Kaggle (переменные KAGGLE_USERNAME/KAGGLE_KEY либо
файл ~/.kaggle/kaggle.json). При отсутствии доступа выводится инструкция.

Использование:
    python -m data.download
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import resolve_path  # noqa: E402

KAGGLE_DATASET = "nih-chest-xrays/sample"
RAW_DIR = resolve_path("data/raw")
MANIFEST_PATH = RAW_DIR / "manifest.json"

MANUAL_INSTRUCTIONS = f"""
[!] Не удалось скачать датасет автоматически.

Настройте доступ к Kaggle одним из способов:
  1. Создайте API-токен на https://www.kaggle.com/settings (раздел API →
     "Create New Token"), сохраните файл в ~/.kaggle/kaggle.json (chmod 600).
  2. Либо экспортируйте переменные окружения:
        export KAGGLE_USERNAME=<ваш_логин>
        export KAGGLE_KEY=<ваш_ключ>

Затем повторите: python -m data.download

Альтернатива (ручная загрузка):
  - Откройте https://www.kaggle.com/datasets/{KAGGLE_DATASET}
  - Скачайте архив, распакуйте и положите так, чтобы получилось:
        data/raw/sample_labels.csv
        data/raw/images/*.png
  - Затем запустите: python -m data.download --skip-download
"""


def find_csv(root: Path) -> Path | None:
    """Ищет CSV с метками (sample_labels.csv или Data_Entry_*.csv)."""
    for pattern in ("sample_labels.csv", "*labels*.csv", "Data_Entry*.csv", "*.csv"):
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    return None


def find_images_dir(root: Path) -> Path | None:
    """Ищет каталог, содержащий наибольшее число .png (изображения)."""
    best_dir: Path | None = None
    best_count = 0
    dir_counts: dict[Path, int] = {}
    for png in root.rglob("*.png"):
        d = png.parent
        dir_counts[d] = dir_counts.get(d, 0) + 1
    for d, count in dir_counts.items():
        if count > best_count:
            best_count = count
            best_dir = d
    return best_dir


def write_manifest(csv_path: Path, images_dir: Path) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    n_images = len(list(images_dir.glob("*.png")))
    manifest = {
        "csv": str(csv_path),
        "images_dir": str(images_dir),
        "n_images": n_images,
        "dataset": KAGGLE_DATASET,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[ok] Манифест сохранён: {MANIFEST_PATH}")
    print(f"     CSV:        {csv_path}")
    print(f"     Изображения: {images_dir} ({n_images} png)")


def main(skip_download: bool = False) -> None:
    if skip_download:
        root = RAW_DIR
    else:
        try:
            import kagglehub

            print(f"[..] Скачиваю {KAGGLE_DATASET} через kagglehub ...")
            root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
            print(f"[ok] Датасет загружен в кэш: {root}")
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {type(exc).__name__}: {exc}")
            print(MANUAL_INSTRUCTIONS)
            sys.exit(1)

    csv_path = find_csv(root)
    images_dir = find_images_dir(root)
    if csv_path is None or images_dir is None:
        print("[error] Не найден CSV с метками или каталог изображений.")
        print(MANUAL_INSTRUCTIONS)
        sys.exit(1)

    write_manifest(csv_path, images_dir)


if __name__ == "__main__":
    main(skip_download="--skip-download" in sys.argv)
