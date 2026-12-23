FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models \
    OBJECTS_MODEL_PATH=/app/models/yolov8n.pt \
    MODEL_PATH=/app/models/fire_best.pt \
    DATA_DIR=/app/data \
    KNOWLEDGE_DIR=/app/knowledge \
    YOLO_CONFIG_DIR=/app/data/ultralytics \
    ULTRALYTICS_SETTINGS_DIR=/app/data/ultralytics \
    PORT=8000

WORKDIR /app/backend
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

# CPU-only runtime: inference runs on the container CPU without CUDA.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY backend/app ./app
COPY knowledge /app/knowledge
COPY eval /app/eval
COPY samples /app/samples
COPY models /app/models
RUN mkdir -p /app/data/ultralytics

EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
