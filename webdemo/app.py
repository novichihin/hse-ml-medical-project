"""Веб-демо на Gradio для диагностики по рентгенограмме.

Загрузка снимка → таблица вероятностей по 14 классам, Grad-CAM и дисклеймер.

Запуск:
    export CHECKPOINT=models/improved_densenet169.pt   # опционально
    python -m webdemo.app
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
from PIL import Image

from src.constants import DISCLAIMER
from src.inference import Predictor, find_default_checkpoint

_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        ckpt = os.environ.get("CHECKPOINT")
        ckpt_path = Path(ckpt) if ckpt else find_default_checkpoint()
        if ckpt_path is None or not Path(ckpt_path).exists():
            raise RuntimeError(
                "Не найден чекпойнт. Обучите модель или задайте переменную CHECKPOINT."
            )
        _predictor = Predictor(ckpt_path, device="auto")
    return _predictor


def analyze(image: Image.Image):
    if image is None:
        return {}, None, "Загрузите изображение."
    predictor = get_predictor()
    result = predictor.predict(image, with_gradcam=True)

    label_scores = {cls: float(p) for cls, p in result.probs.items()}
    if result.positive:
        summary = "Вероятные патологии (выше порога):\n" + "\n".join(
            f"• {cls}: {p * 100:.1f}%" for cls, p in result.positive
        )
    else:
        summary = "Патологий выше порога не обнаружено."
    summary += f"\n\nGrad-CAM для: {result.gradcam_class}"
    summary += f"\n\n⚠️ {DISCLAIMER}"
    return label_scores, result.gradcam_image, summary


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="ChestX-ray Diagnosis (demo)") as demo:
        gr.Markdown("# 🩻 Диагностика патологий грудной клетки (демо)")
        gr.Markdown(f"⚠️ {DISCLAIMER}")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Рентген-снимок", image_mode="L")
                btn = gr.Button("Анализировать", variant="primary")
            with gr.Column():
                out_labels = gr.Label(num_top_classes=5, label="Вероятности (топ-5)")
                out_cam = gr.Image(label="Grad-CAM (зоны внимания)")
                out_text = gr.Textbox(label="Заключение", lines=8)
        btn.click(analyze, inputs=inp, outputs=[out_labels, out_cam, out_text])
    return demo


if __name__ == "__main__":
    build_interface().launch(server_name="0.0.0.0", server_port=7860)
