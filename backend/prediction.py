"""Model loading and prediction service.

Uses the real trained TensorFlow/Keras models in models/<architecture>_model/.
No random or fallback predictions are generated: if no trained model exists the
service raises ModelNotReadyError and the API returns 503.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from backend.config import Settings, get_settings
from backend.disease_info import DiseaseKnowledgeBase, normalize_language
from backend.preprocessing import MODEL_INPUT_SIZE, preprocess_image

ARCHITECTURES = ("cnn", "mobilenet", "efficientnet")


class ModelNotReadyError(RuntimeError):
    """Raised when no trained model file is available."""


class PredictionService:
    def __init__(self, settings: Settings | None = None, kb: DiseaseKnowledgeBase | None = None):
        self.settings = settings or get_settings()
        self.kb = kb or DiseaseKnowledgeBase(self.settings.diseases_path)
        self._lock = threading.Lock()
        self._model = None
        self._architecture = None
        self._model_name = None
        self._class_names: list[str] = []
        self._load_error: str | None = None

    # ------------------------------------------------------------------
    # Model discovery and loading
    # ------------------------------------------------------------------
    def model_dir(self, architecture: str) -> Path:
        return self.settings.models_dir / f"{architecture}_model"

    def model_file(self, architecture: str) -> Path:
        return self.model_dir(architecture) / "model.keras"

    def available_models(self) -> dict:
        candidates = []
        for arch in ARCHITECTURES:
            model_file = self.model_file(arch)
            metrics_file = self.settings.reports_dir / arch / "metrics.json"
            item = {
                "architecture": arch,
                "available": model_file.exists(),
                "model_path": str(model_file.relative_to(self.settings.project_root)) if model_file.exists() else None,
                "size_mb": round(model_file.stat().st_size / (1024 * 1024), 2) if model_file.exists() else None,
                "test_accuracy": None,
                "f1_macro": None,
            }
            if metrics_file.exists():
                try:
                    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
                    item["test_accuracy"] = metrics.get("accuracy")
                    item["f1_macro"] = metrics.get("f1_macro")
                except (ValueError, OSError):
                    pass
            candidates.append(item)
        return {"models": candidates}

    def resolve_active_architecture(self) -> str | None:
        requested = (self.settings.active_model or "best").lower()
        if requested in ARCHITECTURES:
            return requested if self.model_file(requested).exists() else None
        # "best": read the selected best model, else use the first trained model
        best_info = self.settings.models_dir / "best_model_info.json"
        if best_info.exists():
            try:
                arch = json.loads(best_info.read_text(encoding="utf-8")).get("best_architecture")
                if arch in ARCHITECTURES and self.model_file(arch).exists():
                    return arch
            except (ValueError, OSError):
                pass
        for arch in ("mobilenet", "efficientnet", "cnn"):
            if self.model_file(arch).exists():
                return arch
        return None

    def status(self) -> dict:
        arch = self.resolve_active_architecture()
        return {
            "active_model_setting": self.settings.active_model,
            "active_architecture": arch,
            "model_ready": arch is not None,
            "loaded": self._model is not None,
            "num_classes": len(self._class_names) if self._class_names else None,
            "error": self._load_error,
        }

    def load(self):
        """Load the active Keras model once (thread-safe)."""
        if self._model is not None:
            return self._model, self._architecture, self._class_names
        with self._lock:
            if self._model is not None:
                return self._model, self._architecture, self._class_names
            arch = self.resolve_active_architecture()
            if arch is None:
                self._load_error = "No trained model found in models/. Train one with python -m training.train."
                raise ModelNotReadyError(self._load_error)
            model_dir = self.model_dir(arch)
            model_file = model_dir / "model.keras"
            class_file = model_dir / "class_names.json"
            if not class_file.exists():
                class_file = self.settings.models_dir / "class_names.json"
            if not class_file.exists():
                self._load_error = f"class_names.json is missing for architecture '{arch}'."
                raise ModelNotReadyError(self._load_error)

            import os

            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import tensorflow as tf

            try:
                model = tf.keras.models.load_model(model_file, compile=False)
            except Exception as exc:  # corrupted or incompatible model file
                self._load_error = f"Could not load model {model_file}: {exc}"
                raise ModelNotReadyError(self._load_error) from exc

            class_names = json.loads(class_file.read_text(encoding="utf-8"))
            self._model = model
            self._architecture = arch
            self._class_names = list(class_names)
            self._load_error = None
            return self._model, self._architecture, self._class_names

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self,
        image,
        lang: str = "en",
        top_k: int = 3,
        quality: dict | None = None,
        crop: str | None = None,
    ) -> dict:
        lang = normalize_language(lang)
        started = time.perf_counter()
        model, architecture, class_names = self.load()

        batch = preprocess_image(image, target_size=MODEL_INPUT_SIZE)
        probabilities = np.asarray(model(batch, training=False))[0]

        # Optional crop filter: rank only the classes of the selected crop and
        # renormalize their probabilities so confidence is within that crop.
        crop_filter = None
        if crop:
            wanted = crop.strip().lower()
            mask = np.array(
                [
                    1.0
                    if (self.kb.classes.get(name, {}).get("crop", "").lower() == wanted)
                    else 0.0
                    for name in class_names
                ],
                dtype=np.float64,
            )
            if mask.sum() > 0:
                crop_filter = crop.strip()
                probabilities = probabilities * mask
                total = float(probabilities.sum())
                if total > 0:
                    probabilities = probabilities / total
        top_k = max(1, min(int(top_k), len(class_names)))
        order = np.argsort(probabilities)[::-1][:top_k]

        candidates = []
        for idx in order:
            class_name = class_names[int(idx)]
            info = self.kb.localize_class(class_name, lang) or {
                "class_name": class_name,
                "crop": "Unknown",
                "disease": class_name,
                "is_healthy": False,
                "disease_type": "Unknown",
                "severity": "Unknown",
                "description": "No information available for this class.",
                "symptoms": [],
                "causes": "",
                "prevention": [],
                "organic_treatment": [],
                "chemical_treatment": [],
                "fertilizer": "",
                "language": lang,
                "fallback_fields": [],
            }
            candidates.append(
                {
                    "class_name": class_name,
                    "crop": info["crop"],
                    "disease": info["disease"],
                    "confidence": round(float(probabilities[int(idx)]), 4),
                    "is_healthy": bool(info.get("is_healthy")),
                    "info": info,
                }
            )

        top1 = candidates[0]
        top1_conf = float(probabilities[int(order[0])])
        margin = float(top1_conf - float(probabilities[int(order[1])])) if len(order) > 1 else top1_conf

        warnings = list((quality or {}).get("warnings", []))
        status = "diseased"
        warning = None

        if top1_conf < self.settings.confidence_threshold:
            status = "uncertain"
            warning = (
                f"Low confidence ({top1_conf:.0%}). The leaf image may be unclear, or it may not be one of the "
                f"{len(class_names)} trained crop/disease classes. Retake a sharp, well-lit close-up of a single leaf."
            )
        elif margin < self.settings.low_margin_threshold:
            status = "uncertain"
            warning = (
                "The model sees two or more look-alike possibilities with close scores. "
                "Retake the photo with better light and a clearer view of the symptoms, or ask an agricultural expert."
            )
        elif top1["is_healthy"]:
            status = "healthy"
        else:
            status = "diseased"

        if warnings and not warning:
            warning = warnings[0]

        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        result = {
            "status": status,  # healthy | diseased | uncertain
            # The top prediction is always returned so the UI can show its full
            # details; the warning above says when the result is uncertain.
            "crop": top1["crop"],
            "disease": top1["disease"],
            "class_name": top1["class_name"],
            "crop_filter": crop_filter,
            "confidence": round(top1_conf, 4),
            "is_healthy": bool(top1["is_healthy"]),
            "healthy": status == "healthy",
            "margin": round(margin, 4),
            "warning": warning,
            "warnings": warnings,
            "predictions": candidates,
            "alternatives": candidates[1:],
            "language": lang,
            "model": {
                "architecture": architecture,
                "name": self._model_name_for(architecture),
                "input_size": list(MODEL_INPUT_SIZE),
            },
            "thresholds": {
                "confidence_threshold": self.settings.confidence_threshold,
                "low_margin_threshold": self.settings.low_margin_threshold,
            },
            "latency_ms": latency_ms,
        }
        return result

    @staticmethod
    def _model_name_for(architecture):
        return {
            "cnn": "Custom CNN",
            "mobilenet": "MobileNetV2 (transfer learning)",
            "efficientnet": "EfficientNetB0 (transfer learning)",
        }.get(architecture, architecture)

    def compare(self, image_a, image_b, lang: str = "en", quality_a: dict | None = None, quality_b: dict | None = None):
        lang = normalize_language(lang)
        result_a = self.predict(image_a, lang=lang, quality=quality_a)
        result_b = self.predict(image_b, lang=lang, quality=quality_b)
        a, b = result_a, result_b
        both_certain = a["status"] != "uncertain" and b["status"] != "uncertain"
        same_class = both_certain and a["class_name"] == b["class_name"]
        same_crop = both_certain and a["crop"] == b["crop"]
        confidence_diff = round(abs(a["confidence"] - b["confidence"]), 4)
        notes = []
        if a["status"] == "uncertain" or b["status"] == "uncertain":
            notes.append("At least one image gave an uncertain result. Compare again with clearer images.")
        elif same_class:
            notes.append("Both images show the same crop and disease class.")
        elif same_crop:
            notes.append("Same crop, different disease class.")
        else:
            notes.append("Different crop classes.")
        return {
            "image_a": result_a,
            "image_b": result_b,
            "comparison": {
                "same_class": bool(same_class),
                "same_crop": bool(same_crop),
                "same_health_status": bool(
                    a["status"] == "uncertain" or b["status"] == "uncertain" or a["is_healthy"] == b["is_healthy"]
                ),
                "confidence_difference": confidence_diff,
                "notes": notes,
            },
        }
