# Диагностика патологий грудной клетки по рентгеновским снимкам

Учебно-исследовательский проект: multi-label классификация 14 патологий органов
грудной клетки на подвыборке **NIH ChestX-ray14** с честной методологией оценки,
абляциями, интерпретируемостью (Grad-CAM) и демо (Telegram-бот + веб-интерфейс).

> ⚠️ **Дисклеймер.** Система НЕ является медицинским изделием и НЕ предназначена
> для постановки клинического диагноза. Все результаты носят учебный и
> демонстрационный характер.

---

## Ключевая методологическая позиция

Обучение выполняется **локально** (Apple Silicon / MPS или CPU) на официальной
**подвыборке** ChestX-ray14 (`nih-chest-xrays/sample`, 5606 снимков, ~4 GB).
Поэтому проект нацелен на главный измеримый критерий из ТЗ:

- **Улучшенная модель статистически значимо (bootstrap-CI) превосходит
  собственный baseline (DenseNet-121)**, обученный в идентичных условиях
  (тот же patient-wise split, тот же seed).

Абсолютный порог macro-AUROC ≥ 0.85 — это уровень *полного* датасета (112k) на
большом GPU; конфиги написаны так, что тот же код масштабируется на полные данные
(Kaggle/Colab) без изменений — достаточно подложить полный набор.

---

## Структура репозитория

```
├── configs/            # YAML-конфиги экспериментов (наследование через _base_)
├── data/               # download.py, preprocess.py (скрипты, не данные)
├── src/
│   ├── constants.py    # 14 классов, базовые метрики CheXNet
│   ├── utils.py        # seed, device (MPS), загрузка конфигов
│   ├── dataset.py      # Dataset, аугментации, pos_weight, sampler
│   ├── split.py        # patient-wise split + проверка утечки
│   ├── model.py        # timm-модели, EMA, target-слой для Grad-CAM
│   ├── losses.py       # weighted BCE, focal loss
│   ├── metrics.py      # AUROC, PR-AUC, F1/sens/spec, bootstrap-CI
│   ├── engine.py       # цикл обучения и сбор предсказаний
│   ├── train.py        # обучение (cosine+warmup, early stop, checkpoints)
│   ├── evaluate.py     # оценка + сравнительные таблицы с CI
│   ├── run_ablations.py# абляционная матрица
│   ├── gradcam.py      # тепловые карты + разбор ошибок
│   └── inference.py    # Predictor (общий для демо)
├── bot/                # Telegram-бот (aiogram)
├── webdemo/            # Веб-демо (Gradio)
├── notebooks/          # 01_eda.ipynb
├── reports/            # таблицы, Grad-CAM, отчёт, слайды
├── models/             # чекпойнты
├── run_all.sh          # полный прогон одной командой
├── requirements.txt
└── Dockerfile
```

---

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Доступ к данным (Kaggle)

Датасет качается через `kagglehub`. Настройте API-токен один раз:

1. https://www.kaggle.com/settings → **API → Create New Token** → скачается
   `kaggle.json`.
2. Поместите его: `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
   (или экспортируйте `KAGGLE_USERNAME` / `KAGGLE_KEY`).

Альтернатива — ручная загрузка (см. подсказку в `python -m data.download`).

---

## Полный воспроизводимый прогон

```bash
export PYTHONPATH=$PWD
bash run_all.sh
```

Скрипт выполняет: загрузку → предобработку → patient-wise split → обучение
baseline → обучение улучшенной модели → оценку с bootstrap-CI → Grad-CAM.

### Пошагово

```bash
# 1. Данные
python -m data.download
python -m data.preprocess --size 256
python -m src.split --seed 42

# 2. EDA (опционально)
jupyter notebook notebooks/01_eda.ipynb

# 3. Обучение
python -m src.train --config configs/baseline.yaml   # DenseNet-121 @224px
python -m src.train --config configs/improved.yaml   # DenseNet-169 @256px (улучшенная)

# 4. Оценка (главная таблица проекта)
python -m src.evaluate \
  --baseline models/baseline_densenet121.pt \
  --improved models/improved_densenet169.pt --tta --n-boot 2000

# 5. Абляции (опционально)
python -m src.run_ablations --epochs 5

# 6. Grad-CAM
python -m src.gradcam --checkpoint models/improved_densenet169.pt
```

Логи обучения: `tensorboard --logdir reports/tb`.

---

## Демо

### Telegram-бот

```bash
export BOT_TOKEN=<токен от @BotFather>
export CHECKPOINT=models/improved_densenet169.pt   # опционально
python -m bot.telegram_bot
```

### Веб-демо (Gradio)

```bash
export CHECKPOINT=models/improved_densenet169.pt   # опционально
python -m webdemo.app        # http://localhost:7860
```

### Docker

```bash
docker build -t chestxray-demo .
docker run -p 7860:7860 chestxray-demo                       # веб-демо
docker run -e BOT_TOKEN=<token> chestxray-demo python -m bot.telegram_bot
```

---

## Результаты

Обе модели обучены локально (Apple M4 / MPS) при идентичных условиях (тот же
patient-wise split, `seed=42`). Оценка на тесте с TTA и bootstrap-CI (2000 ресэмплов):

| Модель | macro-AUROC (test) | 95% CI |
|---|---|---|
| Baseline — DenseNet-121 @224px | 0.730 | [0.690, 0.768] |
| **Improved — DenseNet-169 @256px** | **0.762** | **[0.733, 0.788]** |

- **ΔmacroAUROC = +0.032**, 95% CI = **[+0.0002, +0.0643]**, p-like = 0.024
  → улучшение **статистически значимо** (нижняя граница CI > 0). Критерий приёмки выполнен.
- Подробности: `reports/report.md`, `reports/metrics_table.md`, Grad-CAM — `reports/gradcam/`.

## Для проверяющего (без запуска кода)

Оценка возможна через браузер GitHub — запускать проект не обязательно.

| Материал | Путь |
|---|---|
| Отчёт (PDF) | [`reports/report.pdf`](reports/report.pdf) |
| Презентация (PDF) | [`reports/slides.pdf`](reports/slides.pdf) |
| Таблица метрик (improved vs baseline, bootstrap-CI) | [`reports/metrics_table.md`](reports/metrics_table.md) |
| Абляции | [`reports/ablations.md`](reports/ablations.md) |
| Grad-CAM (14 классов + ошибки) | [`reports/gradcam/`](reports/gradcam/) |
| Скриншоты демо | [`reports/demo_preview.png`](reports/demo_preview.png), [`reports/demo_web_ui.png`](reports/demo_web_ui.png) |
| EDA | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |

Чекпойнты (`models/*.pt`) в репозиторий не включены из-за размера; воспроизведение — `bash run_all.sh` после настройки Kaggle API.

## Методология оценки

- **patient-wise split** (по `Patient ID`) с явной проверкой отсутствия утечки.
- Гиперпараметры — только по валидации; тест используется однократно.
- Фиксированный `seed`; выбор устройства MPS→CUDA→CPU.
- Основная метрика — **macro-AUROC**; дополнительно PR-AUC и F1/чувствительность/
  специфичность при порогах, подобранных по валидации.
- **Бутстрэп-CI** (1000 ресэмплов) и парный бутстрэп для ΔAUROC (значимость
  превосходства над baseline).

## Технологии

Python 3.11, PyTorch 2.2, timm, albumentations, scikit-learn, pytorch-grad-cam,
TensorBoard, aiogram, Gradio.

## Источники

1. Rajpurkar et al. *CheXNet* (2017) — базовые per-class AUROC.
2. Wang et al. *ChestX-ray8/14* (CVPR 2017) — датасет и официальный split.
3. Irvin et al. *CheXpert* (AAAI 2019) — дополнительный набор.
