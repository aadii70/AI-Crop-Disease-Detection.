"""Disease knowledge base endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.dependencies import get_kb
from backend.disease_info import normalize_language
from backend.schemas import DiseaseInfo

router = APIRouter(tags=["knowledge base"])


@router.get("/diseases")
def list_diseases(
    lang: str = Query("en", description="Language: en, hi or mr"),
    crop: str | None = Query(None, description="Filter by crop name, e.g. Tomato"),
    include_healthy: bool = Query(True),
):
    kb = get_kb()
    items = kb.list_diseases(lang=normalize_language(lang), crop=crop, include_healthy=include_healthy)
    return {"count": len(items), "language": normalize_language(lang), "items": items}


@router.get("/diseases/{class_name}", response_model=DiseaseInfo)
def get_disease(class_name: str, lang: str = Query("en", description="Language: en, hi or mr")):
    kb = get_kb()
    info = kb.get(class_name, normalize_language(lang))
    if info is None:
        raise HTTPException(status_code=404, detail=f"Unknown class '{class_name}'.")
    return info
