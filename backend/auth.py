"""Authentication.

Local mode (default): no login is needed. Requests are tagged with user 'local-user'.
Firebase mode (optional): set FIREBASE_CREDENTIALS_PATH in .env. The frontend then
signs in with Firebase Authentication and sends `Authorization: Bearer <id-token>`.
No credentials are stored in the repository.
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import HTTPException, Request

from backend.config import Settings, get_settings

_firebase_app = None
_firebase_lock = threading.Lock()
_firebase_init_error: str | None = None


def is_firebase_configured(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    path = settings.firebase_credentials_path
    return bool(path and Path(path).is_file())


def init_firebase(settings: Settings | None = None):
    """Initialise the Firebase Admin SDK once. Returns the auth module or None."""
    global _firebase_app, _firebase_init_error
    settings = settings or get_settings()
    if not is_firebase_configured(settings):
        return None
    if _firebase_app is not None:
        return _firebase_app
    with _firebase_lock:
        if _firebase_app is not None:
            return _firebase_app
        try:
            import firebase_admin
            from firebase_admin import credentials

            cred = credentials.Certificate(settings.firebase_credentials_path)
            options = {}
            if settings.firebase_project_id:
                options["projectId"] = settings.firebase_project_id
            try:
                _firebase_app = firebase_admin.initialize_app(cred, options or None)
            except ValueError:
                # Already initialised by another import
                _firebase_app = firebase_admin.get_app()
            _firebase_init_error = None
        except Exception as exc:  # missing package, bad credentials file, ...
            _firebase_init_error = str(exc)
            _firebase_app = None
        return _firebase_app


def auth_mode(settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    return "firebase" if is_firebase_configured(settings) else "local"


def get_current_user(request: Request) -> dict:
    """FastAPI dependency. Returns {'uid', 'email', 'mode'}."""
    settings = get_settings()
    if not is_firebase_configured(settings):
        return {"uid": "local-user", "email": None, "mode": "local"}

    header = request.headers.get("Authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign-in required. Send a Firebase ID token as a Bearer token.")
    token = header.split(" ", 1)[1].strip()

    app = init_firebase(settings)
    if app is None:
        raise HTTPException(status_code=503, detail=f"Firebase authentication is not available: {_firebase_init_error}")
    try:
        from firebase_admin import auth as firebase_auth

        decoded = firebase_auth.verify_id_token(token)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired sign-in token.")
    return {"uid": decoded.get("uid", "unknown"), "email": decoded.get("email"), "mode": "firebase"}
