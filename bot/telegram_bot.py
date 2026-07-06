"""Telegram-бот (aiogram v3) для демонстрации диагностики.

Пользователь отправляет рентген-снимок → бот возвращает топ вероятных
патологий, Grad-CAM-изображение и дисклеймер. Обрабатывает некорректный ввод.

Запуск:
    export BOT_TOKEN=<токен от BotFather>
    export CHECKPOINT=models/improved_densenet169.pt   # опционально
    python -m bot.telegram_bot

ПДн не хранятся: логируется только факт запроса и размер файла.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import BufferedInputFile, Message
from PIL import Image, UnidentifiedImageError

from src.constants import DISCLAIMER
from src.inference import Predictor, find_default_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("chestxray-bot")

MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB
router = Router()
predictor: Predictor | None = None

WELCOME = (
    "Привет! Я демонстрационный бот для анализа рентгенограмм грудной клетки.\n\n"
    "Пришлите фронтальный рентген-снимок (как фото или файл-изображение), и я "
    "покажу вероятные патологии и карту зон внимания модели (Grad-CAM).\n\n"
    f"⚠️ {DISCLAIMER}"
)


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(WELCOME)


async def _process_image(message: Message, image_bytes: bytes) -> None:
    if len(image_bytes) > MAX_FILE_BYTES:
        await message.answer("Файл слишком большой (>15 МБ). Пришлите меньший снимок.")
        return
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError):
        await message.answer("Не удалось прочитать изображение. Пришлите корректный снимок.")
        return

    assert predictor is not None
    logger.info("inference request | size=%d bytes", len(image_bytes))
    result = predictor.predict(image, with_gradcam=True)

    text = predictor.format_text(result)
    if result.gradcam_image is not None:
        buf = io.BytesIO()
        result.gradcam_image.save(buf, format="PNG")
        buf.seek(0)
        await message.answer_photo(
            BufferedInputFile(buf.read(), filename="gradcam.png"), caption=text[:1024]
        )
        if len(text) > 1024:
            await message.answer(text[1024:])
    else:
        await message.answer(text)


@router.message(F.photo)
async def handle_photo(message: Message, bot: Bot) -> None:
    photo = message.photo[-1]  # максимальное разрешение
    file = await bot.get_file(photo.file_id)
    buf = io.BytesIO()
    await bot.download_file(file.file_path, destination=buf)
    await _process_image(message, buf.getvalue())


@router.message(F.document)
async def handle_document(message: Message, bot: Bot) -> None:
    doc = message.document
    if not (doc.mime_type or "").startswith("image/"):
        await message.answer("Пришлите изображение (PNG/JPEG), а не другой тип файла.")
        return
    file = await bot.get_file(doc.file_id)
    buf = io.BytesIO()
    await bot.download_file(file.file_path, destination=buf)
    await _process_image(message, buf.getvalue())


@router.message()
async def handle_other(message: Message) -> None:
    await message.answer("Пришлите рентген-снимок как фото или файл-изображение.")


async def main() -> None:
    global predictor
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise SystemExit("Не задан BOT_TOKEN. export BOT_TOKEN=<токен от BotFather>")

    ckpt = os.environ.get("CHECKPOINT")
    ckpt_path = Path(ckpt) if ckpt else find_default_checkpoint()
    if ckpt_path is None or not Path(ckpt_path).exists():
        raise SystemExit("Не найден чекпойнт. Обучите модель или задайте CHECKPOINT.")
    logger.info("loading checkpoint: %s", ckpt_path)
    predictor = Predictor(ckpt_path, device="auto")

    bot = Bot(token=token)
    dp = Dispatcher()
    dp.include_router(router)
    logger.info("bot started")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
