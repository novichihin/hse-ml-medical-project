#!/usr/bin/env bash
# Обучение отсутствующей модели, расчёт ансамбля и проверки.
set -euo pipefail

PY="${PYTHON:-.venv/bin/python}"

echo "==> [1/3] Проверка чекпойнта PE-Core-T/16"
if [[ ! -f models/modern_pe_core_tiny.pt ]]; then
  $PY -m src.train --config configs/pe_core.yaml --device auto
else
  echo "    Чекпойнт уже существует, обучение пропущено."
fi

echo "==> [2/3] Ансамблевое исследование по шести моделям"
$PY -m src.run_ensemble_study --device auto

echo "==> [3/3] Проверка моделей, ансамбля и веб-данных"
$PY -m unittest discover -s tests -v

echo "==> Готово"
echo "    Обзор: reports/overview.md"
echo "    Краткий итог: reports/ensemble_showcase.md"
echo "    Технический отчёт: reports/ensemble_study.md"
echo "    Веб-приложение: $PY -m webdemo.app"
