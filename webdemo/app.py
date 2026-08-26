"""Единое Gradio-демо ансамбля и диагностики рентгенограмм.

Первая вкладка читает готовые результаты ансамблевого исследования. Модель для
диагностики произвольного снимка загружается только после запуска анализа.

Запуск:
    export CHECKPOINT=models/improved_densenet169.pt  # опционально
    python -m webdemo.app
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import pandas as pd
from PIL import Image

from src.constants import DISCLAIMER
from src.utils import resolve_path


DEMO_DATA_PATH = Path(__file__).resolve().parent / "data" / "ensemble_demo_data.json"

APP_CSS = """
.gradio-container {
  max-width: 1220px !important;
  margin: 0 auto !important;
}
.app-kicker {
  color: #0f766e;
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
}
.app-subtitle {
  color: #475569;
  max-width: 920px;
}
.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 8px 0 18px;
}
.metric-card {
  background: #ffffff;
  border: 1px solid #d9e2e7;
  border-top: 3px solid #0f766e;
  border-radius: 6px;
  min-height: 142px;
  padding: 14px;
}
.metric-name {
  color: #334155;
  font-size: 0.82rem;
  font-weight: 700;
}
.metric-value {
  color: #0f172a;
  font-size: 1.55rem;
  font-weight: 750;
  line-height: 1.25;
  margin-top: 7px;
}
.metric-baseline {
  color: #64748b;
  font-size: 0.78rem;
  margin-top: 5px;
}
.metric-delta {
  color: #166534;
  font-size: 0.82rem;
  font-weight: 700;
  margin-top: 8px;
}
.result-note {
  background: #f0fdfa;
  border-left: 4px solid #0f766e;
  border-radius: 4px;
  color: #134e4a !important;
  padding: 10px 12px;
}
.result-note * {
  color: #134e4a !important;
}
.case-summary {
  background: #fffbeb;
  border-left: 4px solid #d97706;
  border-radius: 4px;
  color: #422006 !important;
  padding: 10px 12px;
}
.case-summary * {
  color: #422006 !important;
}
.case-summary strong {
  color: #1c1917 !important;
}
@media (max-width: 900px) {
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .metric-grid { grid-template-columns: 1fr; }
}
"""

_predictor: Any | None = None


def load_ensemble_demo_data(path: Path = DEMO_DATA_PATH) -> dict:
    """Загружает и минимально проверяет фактические данные веб-демо."""
    if not path.exists():
        raise FileNotFoundError(
            "Нет данных ансамблевого демо. Запустите python -m "
            "src.run_ensemble_study."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {"source", "models", "methods", "metrics", "consensus", "showcase_cases"}
    missing = sorted(required - data.keys())
    if missing:
        raise ValueError("В данных ансамбля отсутствуют поля: " + ", ".join(missing))
    if len(data["models"]) < 3 or len(data["showcase_cases"]) != 5:
        raise ValueError("Для демо нужны минимум три модели и пять случаев.")
    if any(len(case["models"]) != len(data["models"]) for case in data["showcase_cases"]):
        raise ValueError("Число голосов в примерах не совпадает с числом моделей.")
    return data


ENSEMBLE_DATA = load_ensemble_demo_data()


def get_predictor() -> Any:
    """Лениво создаёт Predictor только для вкладки диагностики."""
    global _predictor
    if _predictor is None:
        from src.inference import Predictor, find_default_checkpoint

        checkpoint = os.environ.get("CHECKPOINT")
        checkpoint_path = Path(checkpoint) if checkpoint else find_default_checkpoint()
        if checkpoint_path is None or not Path(checkpoint_path).exists():
            raise RuntimeError(
                "Не найден чекпойнт. Укажите путь в переменной CHECKPOINT."
            )
        _predictor = Predictor(checkpoint_path, device="auto")
    return _predictor


def analyze(image: Image.Image | None):
    """Выполняет диагностику одного загруженного снимка."""
    if image is None:
        return pd.DataFrame(), None, "Загрузите изображение."
    try:
        predictor = get_predictor()
    except (FileNotFoundError, RuntimeError) as error:
        return (
            pd.DataFrame(),
            None,
            "Диагностика снимка недоступна: " + str(error),
        )

    result = predictor.predict(image, with_gradcam=True)
    rows = []
    sorted_probs = sorted(
        result.probs.items(),
        key=lambda item: (
            item[1] < result.thresholds[item[0]],
            -item[1],
        ),
    )
    for class_name, probability in sorted_probs:
        threshold = result.thresholds[class_name]
        rows.append(
            {
                "Патология": class_name,
                "Оценка модели, %": round(float(probability) * 100, 1),
                "Порог, %": round(float(threshold) * 100, 1),
                "Решение": "Выше порога" if probability >= threshold else "Ниже порога",
            }
        )

    if result.positive:
        summary = "Сигналы выше индивидуального порога (не диагноз):\n" + "\n".join(
            f"- {class_name}: {probability * 100:.1f}%"
            for class_name, probability in result.positive
        )
    else:
        summary = "Ни один класс не превысил индивидуальный порог."
    summary += (
        "\n\nПостановка multi-label: 14 классов оцениваются независимо, "
        "поэтому значения не обязаны суммироваться до 100%."
    )
    summary += (
        f"\n\nМодель: {predictor.arch}, вход "
        f"{predictor.image_size} x {predictor.image_size}."
    )
    summary += f"\nGrad-CAM для класса: {result.gradcam_class}"
    summary += f"\n\n{DISCLAIMER}"
    return pd.DataFrame(rows), result.gradcam_image, summary


def _percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%".replace(".", ",")


def _decimal(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _metric_cards(data: dict) -> str:
    cards = []
    for metric in data["metrics"]:
        is_auroc = metric["name"] == "Macro-AUROC"
        ensemble = (
            _decimal(metric["ensemble"])
            if is_auroc
            else _percent(metric["ensemble"])
        )
        baseline = (
            _decimal(metric["baseline"])
            if is_auroc
            else _percent(metric["baseline"])
        )
        if is_auroc:
            delta = f"{metric['absolute_delta']:+.4f}".replace(".", ",")
        else:
            percentage_points = (
                f"{metric['absolute_delta'] * 100:+.1f}".replace(".", ",")
            )
            relative_delta = (
                f"{metric['relative_delta'] * 100:+.0f}".replace(".", ",")
            )
            delta = (
                f"{percentage_points} п.п. · "
                f"{relative_delta}% относительно"
            )
        cards.append(
            "<div class='metric-card'>"
            f"<div class='metric-name'>{metric['name']}</div>"
            f"<div class='metric-value'>{ensemble}</div>"
            f"<div class='metric-baseline'>DenseNet-169: {baseline}</div>"
            f"<div class='metric-delta'>{delta}</div>"
            f"<div class='metric-baseline'>{metric['ensemble_method']}</div>"
            "</div>"
        )
    return "<div class='metric-grid'>" + "".join(cards) + "</div>"


def _methods_table(data: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Технология": item["name"],
                "Принцип": item["principle"],
                "Назначение": item["purpose"],
            }
            for item in data["methods"]
        ]
    )


def _models_table(data: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Модель": item["display_name"],
                "Год": item.get("year", "—"),
                "Архитектура": item["architecture"],
                "Вход": f"{item['image_size']} px",
                "Top-3 по val": "Да" if item.get("selected_top3") else "Нет",
                "Top-5 по val": "Да" if item.get("selected_top5") else "Нет",
            }
            for item in data["models"]
        ]
    )


def _consensus_table(data: dict) -> pd.DataFrame:
    model_count = int(data["source"]["model_count"])
    return pd.DataFrame(
        [
            {
                "Согласие": (
                    f"{item['agreement']} из {model_count}"
                    + (" (ничья)" if item.get("tie") else "")
                ),
                "Решений «нет»": item.get("negative_decisions", 0),
                "Решений «да»": item.get("positive_decisions", 0),
                "Бинарных решений": item["count"],
                "Доля верных": _percent(item["accuracy"]),
            }
            for item in data["consensus"]
        ]
    )


CASE_LABELS = [
    f"{index}. {item['class']} — {item['scenario'].lower()}"
    for index, item in enumerate(ENSEMBLE_DATA["showcase_cases"], start=1)
]
CASES_BY_LABEL = dict(zip(CASE_LABELS, ENSEMBLE_DATA["showcase_cases"]))


def render_showcase(case_label: str):
    """Возвращает снимок, голоса моделей и краткий разбор случая."""
    case = CASES_BY_LABEL.get(case_label, ENSEMBLE_DATA["showcase_cases"][0])
    image_path = resolve_path(case["image_path"])
    rows = [
        {
            "Модель": model["display_name"],
            "Оценка, %": round(model["score"] * 100, 1),
            "Порог, %": round(model["threshold"] * 100, 1),
            "Голос": "Да" if model["vote"] else "Нет",
        }
        for model in case["models"]
    ]
    truth = "патология присутствует" if case["truth"] else "патология отсутствует"
    majority = "да" if case["majority"] else "нет"
    expert = "да" if case["expert"] else "нет"
    classwise = "да" if case["classwise_vote"] else "нет"
    model_count = int(ENSEMBLE_DATA["source"]["model_count"])
    summary = (
        f"<div class='case-summary'><strong>{case['scenario']}</strong><br>"
        f"Класс: <strong>{case['class']}</strong>. Истина: <strong>{truth}</strong>.<br>"
        f"Итоговое большинство 2/3: <strong>{majority}</strong> "
        f"(голоса «да»: {case['top3_votes_positive']} из 3). "
        f"Среди всех {model_count} моделей: {case['votes_positive']} голосов «да». "
        f"Классовый эксперт {case['expert_display_name']}: <strong>{expert}</strong>. "
        f"Поклассовое правило {case['classwise_k']}/{model_count}: "
        f"<strong>{classwise}</strong>."
        "</div>"
    )
    return str(image_path), pd.DataFrame(rows), summary


def update_showcase(case_label: str):
    """Обновляет снимок вместе с подписью выбранной патологии."""
    case = CASES_BY_LABEL.get(case_label, ENSEMBLE_DATA["showcase_cases"][0])
    image_path, votes, summary = render_showcase(case_label)
    image_update = gr.update(
        value=image_path,
        label=f"Рентгенограмма · выбранная патология: {case['class']}",
    )
    return image_update, votes, summary


def build_interface() -> gr.Blocks:
    source = ENSEMBLE_DATA["source"]
    ranking_method = next(
        item["ensemble_method"]
        for item in ENSEMBLE_DATA["metrics"]
        if item["name"] == "Macro-AUROC"
    )
    decision_method = next(
        item["ensemble_method"]
        for item in ENSEMBLE_DATA["metrics"]
        if item["name"] == "Micro-F1"
    )
    unanimous = ENSEMBLE_DATA["consensus"][-1]
    initial_image, initial_votes, initial_summary = render_showcase(CASE_LABELS[0])
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_sm,
    )
    with gr.Blocks(
        title="Ансамбль моделей для анализа рентгенограмм",
        theme=theme,
        css=APP_CSS,
    ) as demo:
        gr.HTML("<div class='app-kicker'>NIH ChestX-ray14 · исследовательское демо</div>")
        gr.Markdown("# Ансамбль моделей для анализа рентгенограмм")
        gr.HTML(
            f"<div class='app-subtitle'>{source['model_count']} готовых моделей, "
            "шесть способов "
            "объединения. Параметры зафиксированы на val, результаты рассчитаны "
            f"на test: {source['samples']} снимков, {source['classes']} патологий.</div>"
        )

        with gr.Tabs():
            with gr.Tab("Ансамблевое исследование"):
                gr.HTML(_metric_cards(ENSEMBLE_DATA))
                gr.HTML(
                    "<div class='result-note'><strong>Итог:</strong> для "
                    f"ранжирования выбран метод «{ranking_method}», для бинарных "
                    f"решений — «{decision_method}». Оба правила зафиксированы "
                    "по результатам val.</div>"
                )

                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        gr.Markdown("## Технологии ансамблирования")
                        gr.Dataframe(
                            value=_methods_table(ENSEMBLE_DATA),
                            interactive=False,
                            wrap=True,
                            label=None,
                        )
                    with gr.Column(scale=2):
                        gr.Markdown("## Проверенные модели")
                        gr.Dataframe(
                            value=_models_table(ENSEMBLE_DATA),
                            interactive=False,
                            wrap=True,
                            label=None,
                        )

                gr.Markdown(
                    f"## Надёжность согласия {source['model_count']} моделей"
                )
                gr.Dataframe(
                    value=_consensus_table(ENSEMBLE_DATA),
                    interactive=False,
                    wrap=True,
                    label="Корректность бинарных решений снимок × патология",
                )
                gr.Markdown(
                    "Строка с половиной голосов обозначает ничью. Строгое "
                    "большинство не принимает положительное решение, а экспертный "
                    "каскад передаёт такой случай классовому эксперту. "
                    f"В строке {source['model_count']}/{source['model_count']} "
                    f"получено {unanimous.get('positive_decisions', 0)} решений «да» "
                    f"и {unanimous.get('negative_decisions', 0)} решений «нет», "
                    "поэтому она описывает только наблюдавшееся направление голосов."
                )

                gr.Markdown("## Показательные разногласия моделей")
                case_selector = gr.Dropdown(
                    choices=CASE_LABELS,
                    value=CASE_LABELS[0],
                    label="Тестовый случай",
                )
                with gr.Row(equal_height=False):
                    case_image = gr.Image(
                        value=initial_image,
                        label=(
                            "Рентгенограмма · выбранная патология: "
                            f"{ENSEMBLE_DATA['showcase_cases'][0]['class']}"
                        ),
                        interactive=False,
                        height=440,
                    )
                    with gr.Column():
                        case_summary = gr.HTML(value=initial_summary)
                        case_votes = gr.Dataframe(
                            value=initial_votes,
                            interactive=False,
                            wrap=True,
                            label=(
                                "Оценки и голоса "
                                f"{source['model_count']} моделей"
                            ),
                        )
                case_selector.change(
                    update_showcase,
                    inputs=case_selector,
                    outputs=[case_image, case_votes, case_summary],
                )

            with gr.Tab("Диагностика снимка"):
                gr.Markdown(
                    "## Оценка 14 патологий одной моделью\n"
                    "Результат носит только учебно-исследовательский характер."
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2):
                        input_image = gr.Image(
                            type="pil",
                            label="Рентгенограмма",
                            image_mode="L",
                            height=440,
                        )
                        analyze_button = gr.Button("Провести анализ", variant="primary")
                    with gr.Column(scale=3):
                        output_labels = gr.Dataframe(
                            headers=[
                                "Патология",
                                "Оценка модели, %",
                                "Порог, %",
                                "Решение",
                            ],
                            datatype=["str", "number", "number", "str"],
                            row_count=(14, "fixed"),
                            col_count=(4, "fixed"),
                            label="Результаты по всем классам",
                            wrap=True,
                        )
                        output_cam = gr.Image(label="Grad-CAM", height=360)
                        output_text = gr.Textbox(
                            label="Интерпретация результата",
                            lines=10,
                        )
                analyze_button.click(
                    analyze,
                    inputs=input_image,
                    outputs=[output_labels, output_cam, output_text],
                )
    return demo


if __name__ == "__main__":
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7861"))
    build_interface().launch(server_name="0.0.0.0", server_port=server_port)
