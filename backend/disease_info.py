"""Disease knowledge base: crops, diseases, symptoms, treatments (EN / HI / MR)."""

from __future__ import annotations

import json
from pathlib import Path

SUPPORTED_LANGUAGES = ("en", "hi", "mr")
I18N_FIELDS = (
    "crop",
    "disease",
    "description",
    "causes",
    "symptoms",
    "prevention",
    "organic_treatment",
    "chemical_treatment",
    "fertilizer",
)


def normalize_language(lang: str | None) -> str:
    lang = (lang or "en").lower()[:2]
    return lang if lang in SUPPORTED_LANGUAGES else "en"


class DiseaseKnowledgeBase:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Disease knowledge base not found: {self.path}. Run scripts/build_disease_kb.py."
            )
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.meta = raw.get("meta", {})
        self.classes = raw.get("classes", {})
        self.crops = raw.get("crops", {})

    @property
    def languages(self):
        return list(SUPPORTED_LANGUAGES)

    def class_names(self):
        return sorted(self.classes.keys())

    def localize_class(self, class_name: str, lang: str = "en") -> dict | None:
        entry = self.classes.get(class_name)
        if entry is None:
            return None
        lang = normalize_language(lang)
        result = {k: v for k, v in entry.items() if k != "i18n"}
        result["class_name"] = class_name
        result["language"] = lang
        result["fallback_fields"] = []
        if lang != "en":
            translations = entry.get("i18n", {}).get(lang, {})
            for field in I18N_FIELDS:
                if field in translations and translations[field] not in (None, "", []):
                    result[field] = translations[field]
                elif field in result:
                    result["fallback_fields"].append(field)
        return result

    def get(self, class_name: str, lang: str = "en") -> dict | None:
        return self.localize_class(class_name, lang)

    def list_diseases(self, lang: str = "en", crop: str | None = None, include_healthy: bool = True):
        items = []
        for class_name in self.class_names():
            entry = self.localize_class(class_name, lang)
            if crop and entry.get("crop", "").lower() != crop.lower():
                continue
            if not include_healthy and entry.get("is_healthy"):
                continue
            items.append(
                {
                    "class_name": class_name,
                    "crop": entry["crop"],
                    "disease": entry["disease"],
                    "is_healthy": entry["is_healthy"],
                    "disease_type": entry["disease_type"],
                    "severity": entry["severity"],
                    "description": entry["description"],
                    "language": entry["language"],
                }
            )
        return items

    def list_crops(self, lang: str = "en"):
        lang = normalize_language(lang)
        result = []
        for crop_name in sorted(self.crops.keys()):
            crop = self.crops[crop_name]
            localized_name = crop_name
            if lang != "en":
                localized_name = crop.get("i18n", {}).get(lang, crop_name)
            class_names = list(crop.get("classes", []))
            healthy = [c for c in class_names if self.classes.get(c, {}).get("is_healthy")]
            result.append(
                {
                    "crop": crop_name,
                    "name": localized_name,
                    "language": lang,
                    "class_names": class_names,
                    "total_classes": len(class_names),
                    "disease_classes": len(class_names) - len(healthy),
                    "healthy_classes": len(healthy),
                }
            )
        return result

    def summary(self):
        healthy = sum(1 for c in self.classes.values() if c.get("is_healthy"))
        return {
            "supported_crops": len(self.crops),
            "total_classes": len(self.classes),
            "healthy_classes": healthy,
            "disease_classes": len(self.classes) - healthy,
            "languages": list(SUPPORTED_LANGUAGES),
        }
