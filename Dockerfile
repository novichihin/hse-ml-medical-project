# Docker-образ для инференса и демо (CPU). Обучение — локально/на GPU-платформе.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Системные зависимости для OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Ставим CPU-сборку torch для компактности образа.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2 \
    && pip install -r requirements.txt

COPY src/ ./src/
COPY bot/ ./bot/
COPY webdemo/ ./webdemo/
COPY configs/ ./configs/
COPY models/ ./models/

EXPOSE 7860

# По умолчанию запускаем веб-демо (Gradio). Для бота переопределите команду:
#   docker run -e BOT_TOKEN=... <image> python -m bot.telegram_bot
CMD ["python", "-m", "webdemo.app"]
