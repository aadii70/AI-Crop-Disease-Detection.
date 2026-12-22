"""Pydantic response models for the OpenAPI documentation."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class DiseaseInfo(BaseModel):
    class_name: str
    crop: str
    disease: str
    is_healthy: bool
    disease_type: str
    severity: str
    description: str
    symptoms: list[str] = Field(default_factory=list)
    causes: str = ""
    prevention: list[str] = Field(default_factory=list)
    organic_treatment: list[str] = Field(default_factory=list)
    chemical_treatment: list[str] = Field(default_factory=list)
    fertilizer: str = ""
    language: str = "en"
    fallback_fields: list[str] = Field(default_factory=list)


class PredictionItem(BaseModel):
    class_name: str
    crop: str
    disease: str
    confidence: float
    is_healthy: bool
    info: DiseaseInfo


class ModelInfo(BaseModel):
    architecture: str
    name: str
    input_size: list[int]


class PredictResponse(BaseModel):
    id: Optional[int] = None
    status: str = Field(description="healthy | diseased | uncertain")
    crop: Optional[str]
    disease: Optional[str]
    class_name: Optional[str]
    confidence: float
    is_healthy: bool
    healthy: bool
    margin: float
    warning: Optional[str]
    warnings: list[str]
    predictions: list[PredictionItem]
    alternatives: list[PredictionItem]
    language: str
    model: ModelInfo
    thresholds: dict[str, float]
    quality: Optional[dict[str, Any]] = None
    latency_ms: Optional[float] = None
    created_at: Optional[str] = None
    image_url: Optional[str] = None
    report_url: Optional[str] = None


class CropInfo(BaseModel):
    crop: str
    name: str
    language: str
    class_names: list[str]
    total_classes: int
    disease_classes: int
    healthy_classes: int


class HistoryItem(BaseModel):
    id: int
    created_at: str
    language: str = "en"
    original_filename: Optional[str] = None
    stored_image: Optional[str] = None
    crop: Optional[str] = None
    disease: Optional[str] = None
    class_name: Optional[str] = None
    confidence: Optional[float] = None
    is_healthy: bool = False
    status: str = "uncertain"
    warning: Optional[str] = None
    model_architecture: Optional[str] = None
    top_k: list[dict[str, Any]] = Field(default_factory=list)
    quality: dict[str, Any] = Field(default_factory=dict)
    latency_ms: Optional[float] = None


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_ready: bool
    active_architecture: Optional[str]
    num_classes: Optional[int]
    num_crops: int
    auth_mode: str
    database: str
    detail: Optional[str] = None
