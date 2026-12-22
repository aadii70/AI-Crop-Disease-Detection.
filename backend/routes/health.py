"""Health and configuration endpoints."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from fastapi import APIRouter

from backend import auth
from backend.config import get_settings
from backend.dependencies import get_kb, get_prediction_service
from backend.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    settings = get_settings()
    service = get_prediction_service()
    kb = get_kb()
    status = service.status()

    database_state = "ok"
    try:
        conn = sqlite3.connect(str(settings.database_path))
        conn.execute("SELECT 1")
        conn.close()
    except Exception as exc:
        database_state = f"error: {exc}"

    return {
        "status": "ok" if database_state == "ok" else "degraded",
        "version": settings.app_version,
        "model_ready": status["model_ready"],
        "active_architecture": status["active_architecture"],
        "num_classes": len(kb.classes),
        "num_crops": len(kb.crops),
        "auth_mode": auth.auth_mode(settings),
        "database": database_state,
        "detail": status.get("error") or (None if status["model_ready"] else "No trained model found. Train a model first."),
    }


@router.get("/config")
def public_config():
    """Public (non-secret) client configuration for the frontend."""
    settings = get_settings()
    return {
        "app_name": "AI-Based Crop Disease Detection System",
        "version": settings.app_version,
        "languages": ["en", "hi", "mr"],
        "auth_mode": auth.auth_mode(settings),
        "firebase": {
            "apiKey": settings.firebase_web_api_key,
            "authDomain": settings.firebase_auth_domain,
            "projectId": settings.firebase_project_id or settings.firebase_web_project_id,
            "appId": settings.firebase_app_id,
        }
        if auth.auth_mode(settings) == "firebase"
        else None,
        "thresholds": {
            "confidence": settings.confidence_threshold,
            "low_margin": settings.low_margin_threshold,
        },
        "limits": {"max_upload_mb": settings.max_upload_bytes // (1024 * 1024)},
        "server_time": datetime.now(timezone.utc).isoformat(),
    }
