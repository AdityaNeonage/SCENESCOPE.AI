from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
FIREWATCH_DIR = APP_DIR.parents[1]
REPO_DIR = FIREWATCH_DIR.parent


def _csv_env(name: str, default: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, default).split(",") if part.strip())


_IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes", "on"}
_DEFAULT_DATA_DIR = Path("/tmp/scenescope-data") if _IS_VERCEL else (FIREWATCH_DIR / "data")
_DEFAULT_MAX_UPLOAD_MB = "4" if _IS_VERCEL else "50"
_DEFAULT_SYNC = "true" if _IS_VERCEL else "false"


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path(os.getenv("MODEL_DIR", str(REPO_DIR / "models"))).expanduser()
    objects_model_path: Path = Path(os.getenv("OBJECTS_MODEL_PATH", str(REPO_DIR / "yolov8n.pt"))).expanduser()
    model_path: Path = Path(os.getenv("MODEL_PATH", str(REPO_DIR / "models" / "fire_best.pt"))).expanduser()
    model_url: str = os.getenv("MODEL_URL", "")
    model_sha256: str = os.getenv("MODEL_SHA256", "")
    fire_class_names: tuple[str, ...] = _csv_env("FIRE_CLASS_NAMES", "")
    allowed_origins: tuple[str, ...] = _csv_env("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", _DEFAULT_MAX_UPLOAD_MB))
    max_duration_s: int = int(os.getenv("MAX_DURATION_S", "90"))
    sample_fps: float = float(os.getenv("SAMPLE_FPS", "3"))
    raw_conf_floor: float = float(os.getenv("RAW_CONF_FLOOR", "0.10"))
    job_ttl_minutes: int = int(os.getenv("JOB_TTL_MINUTES", "60"))
    data_dir: Path = Path(os.getenv("DATA_DIR", str(_DEFAULT_DATA_DIR))).expanduser()
    imgsz: int = int(os.getenv("IMGSZ", "640"))
    sync_analysis: bool = os.getenv("SYNC_ANALYSIS", _DEFAULT_SYNC).strip().lower() in {"1", "true", "yes", "on"}
    ai_second_opinion_enabled: bool = os.getenv("AI_SECOND_OPINION_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    gemini_api_key: str = field(default=(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")), repr=False)
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    ai_max_moments: int = int(os.getenv("AI_MAX_MOMENTS", "2"))
    ai_max_images_per_job: int = int(os.getenv("AI_MAX_IMAGES_PER_JOB", "6"))
    ai_max_calls_per_day: int = int(os.getenv("AI_MAX_CALLS_PER_DAY", "50"))
    ai_timeout_s: float = float(os.getenv("AI_TIMEOUT_S", "30"))
    ai_injury_crosscheck_enabled: bool = os.getenv("AI_INJURY_CROSSCHECK_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    knowledge_dir: Path = Path(os.getenv("KNOWLEDGE_DIR", str(FIREWATCH_DIR / "knowledge"))).expanduser()

    def __post_init__(self) -> None:
        if self.max_upload_mb <= 0 or self.max_duration_s <= 0 or self.job_ttl_minutes <= 0:
            raise ValueError("MAX_UPLOAD_MB, MAX_DURATION_S, and JOB_TTL_MINUTES must be positive")
        if not 1 <= self.sample_fps <= 5:
            raise ValueError("SAMPLE_FPS must be between 1 and 5")
        if not 0 <= self.raw_conf_floor <= 1:
            raise ValueError("RAW_CONF_FLOOR must be between 0 and 1")
        if self.imgsz <= 0:
            raise ValueError("IMGSZ must be positive")
        if min(self.ai_max_moments, self.ai_max_images_per_job, self.ai_max_calls_per_day) <= 0 or self.ai_timeout_s <= 0:
            raise ValueError("AI limits and timeout must be positive")


settings = Settings()
