"""Shared application singletons."""

from __future__ import annotations

from functools import lru_cache

from backend.config import get_settings
from backend.disease_info import DiseaseKnowledgeBase
from backend.prediction import PredictionService


@lru_cache(maxsize=1)
def get_kb() -> DiseaseKnowledgeBase:
    return DiseaseKnowledgeBase(get_settings().diseases_path)


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    return PredictionService(get_settings(), get_kb())
