"""Смоук-тест пайплайна на синтетических данных (без скачивания датасета).

Генерирует небольшой синтетический набор, прогоняет split → train (2 модели,
1 эпоха, CPU) → evaluate (сравнение) → gradcam → Predictor. Проверяет, что весь
код работает end-to-end. Артефакты синтетики удаляются вызывающим скриптом.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import PATHOLOGIES  # noqa: E402
from src.utils import resolve_path, set_seed  # noqa: E402

N = 60
SIZE = 64  # маленький размер для скорости смоук-теста


def generate_data() -> Path:
    set_seed(0)
    processed = resolve_path("data/processed")
    images_dir = processed / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    rows = []
    for i in range(N):
        name = f"synthetic_{i:04d}.png"
        arr = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(images_dir / name)
        labels = rng.integers(0, 2, size=len(PATHOLOGIES))
        row = {"Image Index": name, "Patient ID": i // 2, "View Position": "PA"}
        row.update({cls: int(labels[j]) for j, cls in enumerate(PATHOLOGIES)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(processed / "labels.csv", index=False)
    print(f"[smoke] сгенерировано {N} синтетических снимков")
    return images_dir


def main() -> None:
    images_dir = generate_data()

    from src.split import assert_no_leakage, patient_wise_split

    df = pd.read_csv(resolve_path("data/processed/labels.csv"))
    tr, va, te = patient_wise_split(df, 0.6, 0.2, 0.2, seed=0)
    assert_no_leakage(tr, va, te)
    splits = resolve_path("data/splits")
    splits.mkdir(parents=True, exist_ok=True)
    tr.to_csv(splits / "train.csv", index=False)
    va.to_csv(splits / "val.csv", index=False)
    te.to_csv(splits / "test.csv", index=False)
    print("[smoke] split ok")

    from src.train import run_training

    base = {
        "seed": 0,
        "data": {"image_size": SIZE, "batch_size": 8, "num_workers": 0, "augment": True},
        "model": {"pretrained": False, "drop_rate": 0.0},
        "loss": {"name": "weighted_bce"},
        "train": {"epochs": 1, "lr": 1e-3, "warmup_frac": 0.1, "early_stop_patience": 3},
    }
    cfg_b = {**base, "run_name": "baseline_densenet121",
             "model": {**base["model"], "name": "densenet121"}}
    cfg_i = {**base, "run_name": "improved_convnext_tiny", "loss": {"name": "focal"},
             "model": {**base["model"], "name": "convnext_tiny"}}

    ckpt_b, _ = run_training(cfg_b, device="cpu")
    ckpt_i, _ = run_training(cfg_i, device="cpu")
    print("[smoke] train ok:", ckpt_b, ckpt_i)

    import torch

    from src.evaluate import compare_models, evaluate_single

    device = torch.device("cpu")
    evaluate_single(str(ckpt_b), device, split="test", tta=False, n_boot=50)
    compare_models(str(ckpt_b), str(ckpt_i), device, split="test", tta=True, n_boot=50)
    print("[smoke] evaluate ok")

    from src.gradcam import build_gallery, error_analysis

    build_gallery(str(ckpt_i), device, split="test")
    error_analysis(str(ckpt_i), device, split="test", n=2)
    print("[smoke] gradcam ok")

    from src.inference import Predictor

    pred = Predictor(ckpt_i, device="cpu")
    result = pred.predict(images_dir / "synthetic_0000.png")
    assert len(result.probs) == len(PATHOLOGIES)
    assert result.gradcam_image is not None
    print("[smoke] predictor ok | top:", result.top[0])

    print("\n[SMOKE TEST PASSED]")


if __name__ == "__main__":
    main()
