"""FastAPI application for the AI-Based Crop Disease Detection System.

Run from the project root:
    uvicorn backend.app:app --host 127.0.0.1 --port 8000
    python -m backend.app
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import ensure_directories, get_settings
from backend.database import init_db
from backend.dependencies import get_prediction_service
from backend.prediction import ModelNotReadyError
from backend.preprocessing import ImageValidationError
from backend.routes import crops, diseases, health, history, model_performance, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    ensure_directories(settings)
    init_db(settings.database_path)

    service = get_prediction_service()
    if service.resolve_active_architecture() is not None:
        # Warm up TensorFlow and the model in the background so the first request is fast.
        threading.Thread(target=_warmup_model, args=(service,), daemon=True).start()
    yield


def _warmup_model(service):
    try:
        service.load()
    except Exception:
        pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AI-Based Crop Disease Detection System API",
        description=(
            "Detects crop diseases from leaf images with trained TensorFlow/Keras models "
            "(Custom CNN, MobileNetV2, EfficientNetB0), returns disease information and "
            "treatment recommendations in English, Hindi and Marathi, and stores prediction history."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ImageValidationError)
    async def image_validation_handler(request: Request, exc: ImageValidationError):
        return JSONResponse(status_code=exc.status_code, content={"detail": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(ModelNotReadyError)
    async def model_not_ready_handler(request: Request, exc: ModelNotReadyError):
        return JSONResponse(
            status_code=503,
            content={"detail": {"code": "MODEL_NOT_READY", "message": str(exc)}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": {"code": "VALIDATION_ERROR", "message": "Invalid request parameters.", "errors": exc.errors()}},
        )

    for router in (health.router, predict.router, diseases.router, crops.router, history.router, model_performance.router):
        app.include_router(router, prefix="/api")

    # Optional: serve the built React frontend from the same server
    if settings.frontend_dist.is_dir():
        assets_dir = settings.frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_file = settings.frontend_dist / "index.html"

        @app.get("/", include_in_schema=False)
        def serve_index():
            if index_file.is_file():
                return FileResponse(index_file)
            return JSONResponse({"message": "Frontend build not found. Run 'npm run build' inside frontend/."})

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = settings.frontend_dist / full_path
            if candidate.is_file() and settings.frontend_dist.resolve() in candidate.resolve().parents:
                return FileResponse(candidate)
            if index_file.is_file():
                return FileResponse(index_file)
            return JSONResponse({"detail": "Not found"}, status_code=404)
    else:

        @app.get("/", include_in_schema=False)
        def root_info():
            return {
                "name": "AI-Based Crop Disease Detection System API",
                "docs": "/docs",
                "health": "/api/health",
                "note": "Frontend is not built. Run the Vite dev server in frontend/ (npm run dev).",
            }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host="127.0.0.1", port=8000)
