"""Prediction endpoints: single image detection and two-image comparison."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from backend.auth import get_current_user
from backend.config import get_settings
from backend.database import insert_prediction
from backend.dependencies import get_prediction_service
from backend.preprocessing import (
    ImageValidationError,
    save_upload_image,
    sha256_hex,
    validate_image_bytes,
)
from backend.schemas import PredictResponse

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(..., description="Leaf image (JPG, PNG, WEBP or BMP)"),
    lang: str = Form("en", description="Report language: en, hi or mr"),
    top_k: int = Form(3, ge=1, le=5, description="How many top predictions to return"),
    crop: str | None = Form(None, description="Optional crop name to limit the prediction to that crop"),
    user: dict = Depends(get_current_user),
):
    settings = get_settings()
    service = get_prediction_service()

    content = file.file.read(settings.max_upload_bytes + 1)
    try:
        image, quality = validate_image_bytes(content, file.filename or "", settings)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    if crop:
        known_crops = {c["crop"].lower() for c in service.kb.list_crops()}
        if crop.strip().lower() not in known_crops:
            raise HTTPException(
                status_code=400,
                detail={"code": "UNKNOWN_CROP", "message": f"Unknown crop '{crop}'. Use one of the supported crops."},
            )
    result = service.predict(image, lang=lang, top_k=top_k, quality=quality, crop=crop)

    stored_name, _ = save_upload_image(content, file.filename or "leaf.jpg", settings.uploads_dir)
    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "created_at": created_at,
        "user_id": user["uid"],
        "language": result["language"],
        "original_filename": (file.filename or "")[:255],
        "stored_image": stored_name,
        "crop": result["crop"],
        "disease": result["disease"],
        "class_name": result["class_name"],
        "confidence": result["confidence"],
        "is_healthy": int(bool(result["is_healthy"])),
        "status": result["status"],
        "warning": result["warning"],
        "model_architecture": result["model"]["architecture"],
        "top_k_json": [
            {
                "class_name": p["class_name"],
                "crop": p["crop"],
                "disease": p["disease"],
                "confidence": p["confidence"],
                "is_healthy": p["is_healthy"],
            }
            for p in result["predictions"]
        ],
        "quality_json": quality,
        "latency_ms": result["latency_ms"],
        "image_sha256": sha256_hex(content),
    }
    prediction_id = insert_prediction(settings.database_path, record)

    result["id"] = prediction_id
    result["created_at"] = created_at
    result["quality"] = quality
    result["image_url"] = f"/api/history/{prediction_id}/image"
    result["report_url"] = f"/api/history/{prediction_id}/report.pdf"
    return result


@router.post("/compare")
def compare(
    file_a: UploadFile = File(..., description="First leaf image"),
    file_b: UploadFile = File(..., description="Second leaf image"),
    lang: str = Form("en"),
    top_k: int = Form(3, ge=1, le=5),
    user: dict = Depends(get_current_user),
):
    settings = get_settings()
    service = get_prediction_service()

    loaded = []
    for upload in (file_a, file_b):
        content = upload.file.read(settings.max_upload_bytes + 1)
        try:
            image, quality = validate_image_bytes(content, upload.filename or "", settings)
        except ImageValidationError as exc:
            label = "First" if upload is file_a else "Second"
            raise HTTPException(
                status_code=exc.status_code,
                detail={"code": exc.code, "message": f"{label} image: {exc.message}"},
            )
        loaded.append((image, quality))

    (image_a, quality_a), (image_b, quality_b) = loaded
    return service.compare(image_a, image_b, lang=lang, quality_a=quality_a, quality_b=quality_b)
