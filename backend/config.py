"""Application configuration, loaded from environment variables (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent


def _load_dotenv():
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional
        return
    load_dotenv(PROJECT_ROOT / ".env")


_load_dotenv()


def _env(name, default=None):
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_float(name, default):
    try:
        return float(_env(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_int(name, default):
    try:
        return int(_env(name, default))
    except (TypeError, ValueError):
        return int(default)


def _resolve(path_value, base=BACKEND_DIR):
    path = Path(path_value)
    return path if path.is_absolute() else (base / path).resolve()


@dataclass(frozen=True)
class Settings:
    project_root: Path
    backend_dir: Path
    data_dir: Path
    models_dir: Path
    reports_dir: Path
    frontend_dist: Path
    storage_dir: Path
    uploads_dir: Path
    database_path: Path
    diseases_path: Path
    active_model: str
    max_upload_bytes: int
    min_image_dimension: int
    confidence_threshold: float
    low_margin_threshold: float
    blur_threshold: float
    low_brightness: float
    high_brightness: float
    cors_origins: tuple
    firebase_credentials_path: str | None
    firebase_project_id: str | None
    firebase_web_api_key: str | None = None
    firebase_auth_domain: str | None = None
    firebase_app_id: str | None = None
    firebase_web_project_id: str | None = None
    app_version: str = "1.0.0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    storage_dir = _resolve(_env("STORAGE_DIR", "storage"))
    return Settings(
        project_root=PROJECT_ROOT,
        backend_dir=BACKEND_DIR,
        data_dir=PROJECT_ROOT / "data",
        models_dir=PROJECT_ROOT / "models",
        reports_dir=PROJECT_ROOT / "reports",
        frontend_dist=PROJECT_ROOT / "frontend" / "dist",
        storage_dir=storage_dir,
        uploads_dir=storage_dir / "uploads",
        database_path=_resolve(_env("DATABASE_PATH", "storage/crop_disease.db")),
        diseases_path=PROJECT_ROOT / "data" / "diseases.json",
        active_model=_env("ACTIVE_MODEL", "best").lower(),
        max_upload_bytes=_env_int("MAX_UPLOAD_MB", 8) * 1024 * 1024,
        min_image_dimension=_env_int("MIN_IMAGE_DIMENSION", 64),
        confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", 0.60),
        low_margin_threshold=_env_float("LOW_MARGIN_THRESHOLD", 0.10),
        blur_threshold=_env_float("BLUR_THRESHOLD", 25.0),
        low_brightness=_env_float("LOW_BRIGHTNESS_THRESHOLD", 35.0),
        high_brightness=_env_float("HIGH_BRIGHTNESS_THRESHOLD", 235.0),
        cors_origins=tuple(
            origin.strip()
            for origin in _env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
            if origin.strip()
        ),
        firebase_credentials_path=_env("FIREBASE_CREDENTIALS_PATH"),
        firebase_project_id=_env("FIREBASE_PROJECT_ID"),
        firebase_web_api_key=_env("FIREBASE_API_KEY"),
        firebase_auth_domain=_env("FIREBASE_AUTH_DOMAIN"),
        firebase_app_id=_env("FIREBASE_APP_ID"),
        firebase_web_project_id=_env("FIREBASE_WEB_PROJECT_ID"),
    )


def ensure_directories(settings: Settings | None = None):
    settings = settings or get_settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
