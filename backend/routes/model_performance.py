"""Model performance endpoint backed by real evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from backend.config import get_settings
from backend.dependencies import get_prediction_service

router = APIRouter(tags=["model performance"])


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


@router.get("/model-performance")
def model_performance(architecture: str | None = Query(None, description="cnn, mobilenet or efficientnet (default: active model)")):
    settings = get_settings()
    service = get_prediction_service()
    active = architecture or service.resolve_active_architecture()
    if active is None:
        raise HTTPException(
            status_code=503,
            detail="No evaluated model is available yet. Train and evaluate a model first.",
        )

    metrics = _read_json(settings.reports_dir / active / "metrics.json")
    train_summary = _read_json(settings.reports_dir / active / "train_summary.json")
    comparison = _read_json(settings.reports_dir / "model_comparison.json")
    dataset_stats = _read_json(settings.reports_dir / "dataset_stats.json")

    if metrics is None:
        raise HTTPException(
            status_code=404,
            detail=f"No evaluation report found for '{active}'. Run python -m training.evaluate --architecture {active}.",
        )

    return {
        "architecture": active,
        "active_architecture": service.resolve_active_architecture(),
        "split": metrics.get("split"),
        "evaluated_at": metrics.get("evaluated_at"),
        "accuracy": metrics.get("accuracy"),
        "top3_accuracy": metrics.get("top3_accuracy"),
        "precision_macro": metrics.get("precision_macro"),
        "recall_macro": metrics.get("recall_macro"),
        "f1_macro": metrics.get("f1_macro"),
        "precision_weighted": metrics.get("precision_weighted"),
        "recall_weighted": metrics.get("recall_weighted"),
        "f1_weighted": metrics.get("f1_weighted"),
        "num_samples": metrics.get("num_samples"),
        "num_classes": metrics.get("num_classes"),
        "per_class": metrics.get("per_class", []),
        "confusion_matrix": metrics.get("confusion_matrix", []),
        "training": {
            "epochs_run": train_summary.get("epochs_run") if train_summary else None,
            "best_val_accuracy": train_summary.get("best_val_accuracy") if train_summary else None,
            "best_val_loss": train_summary.get("best_val_loss") if train_summary else None,
            "trainable_parameters": train_summary.get("trainable_parameters") if train_summary else None,
            "timings_seconds": train_summary.get("timings_seconds") if train_summary else None,
            "config": {
                k: v
                for k, v in (train_summary.get("config", {}) if train_summary else {}).items()
                if k != "class_names"
            },
        },
        "comparison": comparison.get("models", []) if comparison else [],
        "dataset": dataset_stats.get("summary") if dataset_stats else None,
        "available_models": service.available_models()["models"],
        "figures": {
            "training_curves": f"/api/model-performance/figure/{active}_training_curves.png",
            "confusion_matrix": f"/api/model-performance/figure/{active}_confusion_matrix.png",
        },
    }


@router.get("/model-performance/figure/{figure_name}")
def model_figure(figure_name: str):
    from fastapi.responses import FileResponse

    settings = get_settings()
    safe_name = Path(figure_name).name
    if not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG figures are available.")
    path = settings.reports_dir / "figures" / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(path, media_type="image/png")
