"""Build data/diseases.json from the knowledge-base part files in data/kb/.

The part files hold one JSON object each:

    {"classes": {"<PlantVillage class name>": {...}}, "crops": {...}}

Each class entry has the English fields (crop, disease, is_healthy,
disease_type, severity, description, symptoms, causes, prevention,
organic_treatment, chemical_treatment, fertilizer) and an "i18n" object
with "hi" (Hindi) and "mr" (Marathi) translations.

Usage:
    python scripts/build_disease_kb.py
    python scripts/build_disease_kb.py --check   # compare with dataset classes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = PROJECT_ROOT / "data" / "kb"
OUT_PATH = PROJECT_ROOT / "data" / "diseases.json"

REQUIRED_FIELDS = (
    "crop", "disease", "is_healthy", "disease_type", "severity", "description",
    "symptoms", "causes", "prevention", "organic_treatment", "chemical_treatment", "fertilizer",
)
I18N_FIELDS = ("crop", "disease", "description", "symptoms")

DISCLAIMER = (
    "This information is general decision support for crop disease management. "
    "It is not a substitute for advice from a local agricultural extension officer. "
    "Always read and follow the product label before using any pesticide. "
    "Pesticide names are examples of active ingredients, not dosage recommendations."
)

META = {
    "name": "AI-Based Crop Disease Detection - Disease Knowledge Base",
    "version": "1.0",
    "languages": ["en", "hi", "mr"],
    "class_source": "PlantVillage class folder names (mohanty/PlantVillage, CC BY-SA 3.0)",
    "content_source": "General, publicly documented plant pathology guidance. Symptoms, treatments and fertilizer notes are written in plain language and are not dosage instructions.",
    "disclaimer": DISCLAIMER,
}

CROP_NAMES_HI = {
    "Apple": "सेब", "Blueberry": "ब्लूबेरी", "Cherry": "चेरी", "Corn (maize)": "मक्का",
    "Grape": "अंगूर", "Orange": "संतरा", "Peach": "आड़ू", "Pepper (bell)": "शिमला मिर्च",
    "Potato": "आलू", "Raspberry": "रास्पबेरी", "Soybean": "सोयाबीन",
    "Squash": "स्क्वैश (कद्दू वर्ग)", "Strawberry": "स्ट्रॉबेरी", "Tomato": "टमाटर",
}
CROP_NAMES_MR = {
    "Apple": "सफरचंद", "Blueberry": "ब्लूबेरी", "Cherry": "चेरी", "Corn (maize)": "मका",
    "Grape": "द्राक्ष", "Orange": "संत्री", "Peach": "आरू", "Pepper (bell)": "ढोबळी मिरची",
    "Potato": "बटाटा", "Raspberry": "रास्पबेरी", "Soybean": "सोयाबीन",
    "Squash": "भोपळा वर्ग", "Strawberry": "स्ट्रॉबेरी", "Tomato": "टोमॅटो",
}


def load_parts():
    classes = {}
    crops = {}
    files = sorted(KB_DIR.glob("part*.json"))
    if not files:
        raise SystemExit(f"No knowledge-base part files found in {KB_DIR}")
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for class_name, entry in data.get("classes", {}).items():
            if class_name in classes:
                raise SystemExit(f"Duplicate class '{class_name}' in {path.name}")
            missing = [field for field in REQUIRED_FIELDS if field not in entry]
            if missing:
                raise SystemExit(f"{path.name}: class '{class_name}' misses fields {missing}")
            for lang in ("hi", "mr"):
                if lang not in entry.get("i18n", {}):
                    raise SystemExit(f"{path.name}: class '{class_name}' misses i18n.{lang}")
            classes[class_name] = entry
        for crop_name, crop in data.get("crops", {}).items():
            if crop_name in crops:
                raise SystemExit(f"Duplicate crop '{crop_name}' in {path.name}")
            crops[crop_name] = crop
    return classes, crops


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build data/diseases.json")
    parser.add_argument("--check", action="store_true", help="Only compare with dataset/train class folders")
    args = parser.parse_args(argv)

    classes, crops = load_parts()

    # Fill crop translations and class lists from the class entries.
    for class_name, entry in classes.items():
        crop = crops.setdefault(entry["crop"], {"i18n": {}, "classes": []})
        if class_name not in crop["classes"]:
            crop["classes"].append(class_name)
    for crop_name, crop in crops.items():
        crop["classes"].sort()
        crop["i18n"] = {"hi": CROP_NAMES_HI.get(crop_name, crop_name), "mr": CROP_NAMES_MR.get(crop_name, crop_name)}

    if args.check:
        train_dir = PROJECT_ROOT / "dataset" / "train"
        if train_dir.is_dir():
            dataset_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
            kb_classes = sorted(classes.keys())
            missing_in_kb = sorted(set(dataset_classes) - set(kb_classes))
            extra_in_kb = sorted(set(kb_classes) - set(dataset_classes))
            print(f"[kb] dataset classes: {len(dataset_classes)}, kb classes: {len(kb_classes)}")
            print(f"[kb] missing in kb: {missing_in_kb}")
            print(f"[kb] extra in kb: {extra_in_kb}")
            if missing_in_kb:
                raise SystemExit(1)
        return

    payload = {"meta": META, "crops": dict(sorted(crops.items())), "classes": classes}
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    healthy = sum(1 for c in classes.values() if c["is_healthy"])
    print(f"[kb] wrote {OUT_PATH}: {len(classes)} classes ({healthy} healthy), {len(crops)} crops")


if __name__ == "__main__":
    main()
