"""Prediction history, dashboard and PDF report endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from backend.auth import get_current_user
from backend.config import get_settings
from backend.database import get_prediction, get_stats, list_predictions
from backend.dependencies import get_kb, get_prediction_service
from backend.disease_info import normalize_language
from backend.report import build_prediction_pdf
from backend.schemas import HistoryResponse

router = APIRouter(tags=["history and reports"])


def _get_owned_prediction(prediction_id: int, user: dict):
    settings = get_settings()
    record = get_prediction(settings.database_path, prediction_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Prediction {prediction_id} not found.")
    if record.get("user_id") and record["user_id"] != user["uid"]:
        raise HTTPException(status_code=403, detail="You cannot access this prediction.")
    return record


@router.get("/history", response_model=HistoryResponse)
def history(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, description="Filter: healthy, diseased or uncertain"),
    class_name: str | None = Query(None),
    user: dict = Depends(get_current_user),
):
    settings = get_settings()
    items, total = list_predictions(
        settings.database_path,
        limit=limit,
        offset=offset,
        user_id=user["uid"],
        status=status,
        class_name=class_name,
    )
    for item in items:
        if item.get("stored_image"):
            item["image_url"] = f"/api/history/{item['id']}/image"
            item["report_url"] = f"/api/history/{item['id']}/report.pdf"
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@router.get("/history/{prediction_id}")
def history_item(prediction_id: int, lang: str = Query("en"), user: dict = Depends(get_current_user)):
    record = _get_owned_prediction(prediction_id, user)
    kb = get_kb()
    if record.get("class_name"):
        record["info"] = kb.localize_class(record["class_name"], normalize_language(lang))
    if record.get("stored_image"):
        record["image_url"] = f"/api/history/{record['id']}/image"
        record["report_url"] = f"/api/history/{record['id']}/report.pdf"
    return record


@router.get("/history/{prediction_id}/image")
def history_image(prediction_id: int, user: dict = Depends(get_current_user)):
    settings = get_settings()
    record = _get_owned_prediction(prediction_id, user)
    stored = record.get("stored_image")
    if not stored:
        raise HTTPException(status_code=404, detail="No image stored for this prediction.")
    path = (settings.uploads_dir / stored).resolve()
    if not path.is_file() or settings.uploads_dir.resolve() not in path.parents:
        raise HTTPException(status_code=404, detail="Stored image not found.")
    return FileResponse(path)


@router.get("/history/{prediction_id}/report.pdf")
def history_report(prediction_id: int, lang: str = Query("en"), user: dict = Depends(get_current_user)):
    settings = get_settings()
    record = _get_owned_prediction(prediction_id, user)
    kb = get_kb()
    pdf = build_prediction_pdf(record, kb, lang=lang, uploads_dir=settings.uploads_dir)
    filename = f"crop_disease_report_{prediction_id}.pdf"
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.get("/dashboard")
def dashboard(user: dict = Depends(get_current_user)):
    settings = get_settings()
    kb = get_kb()
    service = get_prediction_service()
    stats = get_stats(settings.database_path, user_id=user["uid"])
    recent, _ = list_predictions(settings.database_path, limit=6, offset=0, user_id=user["uid"])
    for item in recent:
        if item.get("stored_image"):
            item["image_url"] = f"/api/history/{item['id']}/image"
    summary = kb.summary()
    status = service.status()
    return {
        "supported_crops": summary["supported_crops"],
        "total_classes": summary["total_classes"],
        "healthy_classes": summary["healthy_classes"],
        "disease_classes": summary["disease_classes"],
        "total_predictions": stats["total_predictions"],
        "healthy_detections": stats["healthy_detections"],
        "diseased_detections": stats["diseased_detections"],
        "uncertain_detections": stats["uncertain_detections"],
        "average_confidence": stats["average_confidence"],
        "disease_distribution": stats["disease_distribution"],
        "recent_detections": recent,
        "active_architecture": status["active_architecture"],
        "model_ready": status["model_ready"],
    }
