"""Enrich the supplied metadata CSV files with real PlantVillage image paths.

The attached metadata files refer to images but do not contain the image files
themselves (`image_path` is empty). This script connects those metadata rows to
real images from the downloaded PlantVillage colour dataset. Rows whose class is
not part of PlantVillage stay empty and are marked `not_available`.

The metadata files are stored in data/reference/ and are NOT changed in place.
Output goes to dataset/manifests/ (ignored by Git).

Usage:
    python scripts/prepare_dataset.py            # first: download + split images
    python scripts/download_images.py
    python scripts/download_images.py --dataset-root dataset
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_ROOT / "data" / "reference"
DEFAULT_MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "manifest.csv"

# Fruit/disease metadata names -> PlantVillage class folder names
NAME_TO_CLASS = {
    ("Apple", "Apple_scab"): "Apple___Apple_scab",
    ("Apple", "Black_rot"): "Apple___Black_rot",
    ("Apple", "Cedar_apple_rust"): "Apple___Cedar_apple_rust",
    ("Apple", "Healthy"): "Apple___healthy",
    ("Grape", "Black_rot"): "Grape___Black_rot",
    ("Grape", "Esca_Black_Measles"): "Grape___Esca_(Black_Measles)",
    ("Grape", "Leaf_blight_Isariopsis_Leaf_Spot"): "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    ("Grape", "Healthy"): "Grape___healthy",
    ("Orange", "Huanglongbing_Citrus_greening"): "Orange___Haunglongbing_(Citrus_greening)",
    ("Peach", "Bacterial_spot"): "Peach___Bacterial_spot",
    ("Peach", "Healthy"): "Peach___healthy",
    ("Strawberry", "Leaf_scorch"): "Strawberry___Leaf_scorch",
    ("Strawberry", "Healthy"): "Strawberry___healthy",
}


def load_manifest(manifest_path):
    df = pd.read_csv(manifest_path)
    by_class = {name: grp["relative_path"].tolist() for name, grp in df.groupby("class_name")}
    return by_class


def read_reference_table(path):
    """Read a reference file that is either CSV or a Markdown pipe table."""
    first_line = Path(path).open(encoding="utf-8-sig").readline()
    if not first_line.lstrip().startswith("|"):
        return pd.read_csv(path, encoding="utf-8-sig")
    header, rows = None, []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if header is None:
            header = cells
        elif all(set(cell) <= set("-: ") and cell for cell in cells):
            continue  # separator row like | --- | --- |
        else:
            rows.append((cells + [""] * len(header))[: len(header)])
    return pd.DataFrame(rows, columns=header)


def enrich_fruit_metadata(reference_dir, by_class, out_dir):
    src = reference_dir / "fruit_disease_metadata_10000.csv"
    if not src.exists():
        return None
    df = read_reference_table(src)
    paths, statuses = [], []
    counters = {}
    for crop, disease in zip(df["fruit_name"], df["disease_name"]):
        key = (str(crop).strip(), str(disease).strip())
        class_name = NAME_TO_CLASS.get(key)
        images = by_class.get(class_name, []) if class_name else []
        if images:
            idx = counters.get(class_name, 0)
            counters[class_name] = idx + 1
            paths.append(images[idx % len(images)])
            statuses.append("linked_to_plantvillage_image")
        else:
            paths.append("")
            statuses.append("image_not_in_plantvillage")
    df["plantvillage_image_path"] = paths
    df["image_link_status"] = statuses
    out = out_dir / "fruit_disease_metadata_with_images.csv"
    df.to_csv(out, index=False)
    summary = {
        "source_rows": int(len(df)),
        "linked_rows": int((df["image_link_status"] == "linked_to_plantvillage_image").sum()),
        "unlinked_rows": int((df["image_link_status"] == "image_not_in_plantvillage").sum()),
        "note": "Source rows are synthetic prototype metadata. Links point to real PlantVillage images of the same class.",
    }
    return summary


def enrich_crop_metadata(reference_dir, by_class, out_dir):
    src = reference_dir / "crop_disease_metadata_10000.csv"
    if not src.exists():
        return None
    df = read_reference_table(src)
    by_key = {}
    for class_name in by_class:
        if "___" in class_name:
            crop, disease = class_name.split("___", 1)
            by_key[(crop.replace("_", " ").strip().lower(), disease.replace("_", " ").strip().lower())] = class_name

    paths = []
    counters = {}
    for crop, disease in zip(df["crop_name"], df["disease_name"]):
        key = (str(crop).strip().lower(), str(disease).strip().lower())
        class_name = by_key.get(key)
        images = by_class.get(class_name, []) if class_name else []
        if images:
            idx = counters.get(class_name, 0)
            counters[class_name] = idx + 1
            paths.append(images[idx % len(images)])
        else:
            paths.append("")
    df["plantvillage_image_path"] = paths
    out = out_dir / "crop_disease_metadata_with_images.csv"
    df.to_csv(out, index=False)
    return {"source_rows": int(len(df)), "linked_rows": int((df["plantvillage_image_path"] != "").sum())}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Link metadata rows to real PlantVillage images")
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "dataset" / "manifests"))
    args = parser.parse_args(argv)

    manifest = Path(args.manifest)
    if not manifest.exists():
        raise SystemExit(f"Manifest not found: {manifest}. Run scripts/prepare_dataset.py first.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_class = load_manifest(manifest)
    summary = {
        "fruit_metadata": enrich_fruit_metadata(Path(args.reference_dir), by_class, out_dir),
        "crop_metadata": enrich_crop_metadata(Path(args.reference_dir), by_class, out_dir),
    }
    out_file = out_dir / "image_link_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[download_images] wrote enriched metadata to {out_dir}")


if __name__ == "__main__":
    main()
