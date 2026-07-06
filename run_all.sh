#!/usr/bin/env bash
# Полный воспроизводимый прогон пайплайна одним скриптом.
# Требует настроенного доступа к Kaggle (см. README) и активированного venv.
set -euo pipefail

PY="${PYTHON:-.venv/bin/python}"
IMG_SIZE="${IMG_SIZE:-256}"
SEED="${SEED:-42}"

echo "==> [1/7] Загрузка датасета (Kaggle sample)"
$PY -m data.download

echo "==> [2/7] Предобработка (ресайз ${IMG_SIZE}px, матрица меток)"
$PY -m data.preprocess --size "$IMG_SIZE"

echo "==> [3/7] Patient-wise split (seed=${SEED})"
$PY -m src.split --seed "$SEED"

echo "==> [4/7] Обучение baseline (DenseNet-121)"
$PY -m src.train --config configs/baseline.yaml

echo "==> [5/7] Обучение улучшенной модели (DenseNet-169 @256px)"
$PY -m src.train --config configs/improved.yaml

echo "==> [6/7] Оценка: improved vs baseline vs CheXNet (bootstrap-CI)"
$PY -m src.evaluate \
  --baseline models/baseline_densenet121.pt \
  --improved models/improved_densenet169.pt \
  --tta --n-boot 2000

echo "==> [7/7] Grad-CAM галерея и разбор ошибок"
$PY -m src.gradcam --checkpoint models/improved_densenet169.pt

echo "==> Готово. Результаты: reports/metrics_table.md, reports/gradcam/"
echo "    Абляции (опционально): $PY -m src.run_ablations --epochs 5"
