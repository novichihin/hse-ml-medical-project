# Классификация патологий по рентгенограммам

Учебный ML-проект: многометочная классификация 14 патологий на подвыборке NIH ChestX-ray14 с patient-wise split. DenseNet-121 (2017) используется как контрольная модель. В сравнении участвуют DenseNet-169, EfficientNetV2-S, MambaOut-Femto (2025), RapidNet-Ti (2025) и PE-Core-T/16 (2025); поверх их чекпойнтов строится ансамбль.

> Система не является медицинским изделием и не предназначена для постановки клинического диагноза.

## Порядок просмотра

| Шаг | Материал | Зачем |
| --- | --- | --- |
| 1 | [`reports/overview.md`](reports/overview.md) | Цель, данные, архитектуры и итоговые метрики |
| 2 | [`reports/scheme.md`](reports/scheme.md) | Архитектура, рисунки, состав моделей, правила |
| 3 | [`src/ensemble.py`](src/ensemble.py) | Правила объединения моделей в коде |
| 4 | [`reports/ensemble_showcase.md`](reports/ensemble_showcase.md) | Краткая таблица итога ансамбля |
| 5 | [`reports/ensemble_study.md`](reports/ensemble_study.md) | Полные таблицы по методам |

## Главные результаты (без TTA)

| Метрика | Baseline DenseNet-121 | DenseNet-169 | Ансамбль |
| --- | ---: | ---: | ---: |
| Exact-match | **31,4%** | 27,1% | 29,1% |
| Micro-F1 | 26,0% | 23,8% | **26,5%** |
| Macro-AUROC | 0,7304 | 0,7566 | **0,7651** |
| Macro-F1 | 16,4% | 18,4% | **18,5%** |

Для ранжирования используется среднее трёх лучших по `val` моделей; для
бинарных решений — большинство `2 из 3`, выбранное по `val` micro-F1.
MambaOut-Femto, RapidNet-Ti и PE-Core-T/16 обучены и проверены на полных
`val/test`; все они участвуют в шестимодельных вариантах ансамбля.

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
python -m src.run_ensemble_study --device auto
```

Обновляет `reports/ensemble_study.md`, `logs/ensemble_cache/ensemble_study.json`, `webdemo/data/ensemble_demo_data.json`. Кэш содержит версии библиотек и контрольные суммы чекпойнта и split-файла. Повторный запуск без инференса занимает около 47 секунд, включая bootstrap и Grad-CAM-проверку.

Полный сценарий, который обучает только отсутствующий PE-Core:

```bash
./run_all.sh
```

## Обучение моделей 2025 года

```bash
source .venv/bin/activate
python -m src.train --config configs/mambaout.yaml --device auto
python -m src.train --config configs/rapidnet.yaml --device auto
python -m src.train --config configs/pe_core.yaml --device auto
```

Все три модели используют одинаковые split, аугментации, weighted BCE, AdamW и критерий early stopping по val macro-AUROC. Пороговые значения сохраняются из лучшей валидационной эпохи.

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Нужны данные в `data/processed`, разбиения в `data/splits` и чекпойнты:

- `models/improved_densenet169.pt`
- `models/baseline_densenet121.pt`
- `models/improved_effnetv2_s.pt`
- `models/modern_mambaout_femto.pt`
- `models/modern_rapidnet_ti.pt`
- `models/modern_pe_core_tiny.pt`

## Проверка

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

## Структура

```text
reports/overview.md          короткий обзор проекта
reports/scheme.md            архитектура и схемы ансамбля
reports/figures/             рисунки и исходник общей схемы
reports/ensemble_showcase.md краткий итог ансамбля
reports/ensemble_study.md    полные таблицы
src/ensemble.py              правила ансамблирования
src/run_ensemble_study.py    расчёт и отчёт
src/model_zoo.py             сравнение архитектур
src/rapidnet.py              реализация RapidNet-Ti
src/verify_models.py         сквозная проверка моделей 2025 года
webdemo/app.py               Gradio-демо
tests/                       проверки моделей, ансамбля и веб-данных
```
