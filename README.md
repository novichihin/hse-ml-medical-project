# Классификация патологий по рентгенограммам

Учебный ML-проект: многометочная классификация 14 патологий на подвыборке NIH ChestX-ray14 (patient-wise split). Baseline — DenseNet-121; далее сравнение архитектур, улучшение DenseNet-169 и ансамбль пяти готовых чекпойнтов без дообучения.

> Система не является медицинским изделием и не предназначена для постановки клинического диагноза.

## Порядок просмотра

| Шаг | Материал | Зачем |
| --- | --- | --- |
| 1 | [`reports/overview.md`](reports/overview.md) | Цель, данные, метрики, цепочка baseline → DenseNet-169 → ансамбль |
| 2 | [`reports/scheme.md`](reports/scheme.md) | Архитектура, рисунки, состав моделей, правила |
| 3 | [`src/ensemble.py`](src/ensemble.py) | Правила объединения моделей в коде |
| 4 | [`reports/ensemble_showcase.md`](reports/ensemble_showcase.md) | Краткая таблица итога ансамбля |
| 5 | [`reports/ensemble_study.md`](reports/ensemble_study.md) | Полные таблицы по методам |

## Главные результаты (без TTA)

| Метрика | Baseline DenseNet-121 | DenseNet-169 | Ансамбль |
| --- | ---: | ---: | ---: |
| Exact-match | 31,4% | 27,1% | **35,5%** |
| Micro-F1 | 26,0% | 23,8% | **28,6%** |
| Macro-AUROC | 0,7304 | 0,7566 | **0,7651** |
| Macro-F1 | 16,4% | 18,4% | **19,3%** |

Для ранжирования — усреднение вероятностей; для бинарных решений — поклассовое голосование `k из 5` (`k` на `val`).

## Веб-демо

```bash
source .venv/bin/activate
python -m webdemo.app
```

Открыть: `http://127.0.0.1:7861`. Первая вкладка читает сохранённые результаты; модель загружается только при диагностике произвольного снимка.

```bash
export CHECKPOINT=models/improved_densenet169.pt
python -m webdemo.app
```

## Повторный расчёт ансамбля

```bash
source .venv/bin/activate
python -m src.run_ensemble_study --device auto --no-tta-fallback
```

Обновляет `reports/ensemble_study.md`, `logs/ensemble_cache/ensemble_study.json`, `webdemo/data/ensemble_demo_data.json`. При наличии кэша в `logs/ensemble_cache` нейросетевой инференс не повторяется.

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Нужны данные в `data/processed`, разбиения в `data/splits` и чекпойнты:

- `models/improved_densenet169.pt`
- `models/abl_densenet169_224_weighted_bce_aug1.pt`
- `models/baseline_densenet121.pt`
- `models/improved_effnetv2_s.pt`
- `models/abl_densenet121_224_focal_aug1.pt`

## Проверка

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

## Структура

```text
reports/overview.md          короткий обзор проекта
reports/scheme.md            архитектура и схемы ансамбля
reports/figures/             PNG-рисунки схем (в т.ч. architecture_full.png)
reports/ensemble_showcase.md краткий итог ансамбля
reports/ensemble_study.md    полные таблицы
src/ensemble.py              правила ансамблирования
src/run_ensemble_study.py    расчёт и отчёт
src/model_zoo.py             сравнение архитектур
webdemo/app.py               Gradio-демо
tests/                       проверки ансамбля
```
