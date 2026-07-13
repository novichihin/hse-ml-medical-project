#!/usr/bin/env bash
# Повторный расчёт ансамблевого исследования и прогон unit-тестов.
set -euo pipefail

PY="${PYTHON:-.venv/bin/python}"

echo "==> [1/2] Ансамблевое исследование по пяти готовым моделям"
$PY -m src.run_ensemble_study --device auto --no-tta-fallback

echo "==> [2/2] Проверка технологий ансамбля и данных веб-демо"
$PY -m unittest discover -s tests -v

echo "==> Готово"
echo "    Обзор: reports/overview.md"
echo "    Краткий итог: reports/ensemble_showcase.md"
echo "    Технический отчёт: reports/ensemble_study.md"
echo "    Веб-приложение: $PY -m webdemo.app"
