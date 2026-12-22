"""Crop listing endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Query

from backend.dependencies import get_kb
from backend.disease_info import normalize_language
from backend.schemas import CropInfo

router = APIRouter(tags=["knowledge base"])


@router.get("/crops", response_model=list[CropInfo])
def list_crops(lang: str = Query("en", description="Language: en, hi or mr")):
    kb = get_kb()
    return kb.list_crops(normalize_language(lang))
