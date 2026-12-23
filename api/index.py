"""Vercel Python serverless entrypoint serving the SceneScope FastAPI app."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
MODELS_DIR = ROOT_DIR / "models"
TMP_DATA_DIR = Path("/tmp/scenescope-data")

os.environ.setdefault("MODEL_DIR", str(MODELS_DIR))
os.environ.setdefault("OBJECTS_MODEL_PATH", str(MODELS_DIR / "yolov8n.pt"))
os.environ.setdefault("MODEL_PATH", str(MODELS_DIR / "fire_best.pt"))
os.environ.setdefault("KNOWLEDGE_DIR", str(ROOT_DIR / "knowledge"))
os.environ.setdefault("DATA_DIR", str(TMP_DATA_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(TMP_DATA_DIR / "ultralytics"))
os.environ.setdefault("ULTRALYTICS_SETTINGS_DIR", str(TMP_DATA_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(TMP_DATA_DIR / "matplotlib"))
os.environ.setdefault("SYNC_ANALYSIS", "true")
os.environ.setdefault("MAX_UPLOAD_MB", "4")

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402, F401
