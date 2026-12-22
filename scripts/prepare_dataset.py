"""Validate, clean and split the PlantVillage colour images.

Steps:
  1. Read `dataset/raw/plantvillage/color/<Crop>___<Disease>/*.JPG`.
  2. Remove corrupted / unreadable images and exact duplicates (MD5).
  3. Optionally remove near-duplicates with an average-hash Hamming distance.
  4. Optionally cap the number of images per class (stratified random sample).
  5. Create a stratified 70% / 15% / 15% train / validation / test split.
  6. Copy images into dataset/train, dataset/validation, dataset/test
     (crop-wise and disease-wise folders come from the class folder names).
  7. Write dataset/manifests/manifest.csv and reports/dataset_stats.json.

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --max-per-class 120 --clean
    python scripts/prepare_dataset.py --max-per-class 0          # full dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "dataset" / "raw" / "plantvillage" / "color"
DEFAULT_OUT = PROJECT_ROOT / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_class_name(class_name):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight', False)."""
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
    else:
        crop, disease = class_name, "Unknown"
    crop = crop.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip()
    is_healthy = disease.lower() == "healthy"
    return crop, disease, is_healthy


def md5_of_file(path):
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB").load()
        return True
    except Exception:
        return False


def average_hash(path, size=8):
    try:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L").resize((size, size)), dtype=np.float32)
        return (arr > arr.mean()).flatten()
    except Exception:
        return None


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def collect_split(images, ratios, rng):
    """Stratified split for one class. Returns dict split -> list of paths."""
    images = sorted(images)
    rng.shuffle(images)
    n = len(images)
    n_train = int(round(n * ratios["train"]))
    n_val = int(round(n * ratios["validation"]))
    n_train = min(max(n_train, 1), n - 2) if n >= 3 else n
    n_val = min(max(n_val, 1), n - n_train) if n >= 3 else 0
    return {
        "train": images[:n_train],
        "validation": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate, clean and split the dataset")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Folder with class subfolders")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT), help="Dataset root (will contain train/validation/test)")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--max-per-class", type=int, default=120, help="Cap images per class before splitting (0 = use all)")
    parser.add_argument("--near-dup-hamming", type=int, default=0, help="Remove near-duplicates at or below this 64-bit Hamming distance (0 = off)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete existing train/validation/test folders first")
    parser.add_argument("--min-per-class", type=int, default=3, help="Skip classes with fewer images than this")
    args = parser.parse_args(argv)

    total_ratio = args.train + args.val + args.test
    if abs(total_ratio - 1.0) > 0.01:
        raise SystemExit("Split ratios must add up to 1.0 (default 0.70 / 0.15 / 0.15)")
    ratios = {"train": args.train, "validation": args.val, "test": args.test}

    source = Path(args.source)
    out_dir = Path(args.out_dir)
    if not source.is_dir():
        raise SystemExit(f"Source folder not found: {source}. Run scripts/download_dataset.py first.")

    class_dirs = sorted(p for p in source.iterdir() if p.is_dir())
    if not class_dirs:
        raise SystemExit(f"No class folders in {source}")

    for split in ("train", "validation", "test"):
        split_dir = out_dir / split
        if args.clean and split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        (split_dir / ".gitkeep").touch()

    rng = random.Random(args.seed)
    stats = {"source": str(source), "seed": args.seed, "ratios": ratios, "max_per_class": args.max_per_class,
             "near_dup_hamming": args.near_dup_hamming, "classes": {}, "corrupted": [], "exact_duplicates": 0,
             "near_duplicates": 0, "skipped_classes": []}
    manifest_rows = []
    total = Counter()

    for class_dir in class_dirs:
        class_name = class_dir.name
        crop, disease, is_healthy = parse_class_name(class_name)
        raw_files = sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

        valid, seen_md5, kept_hashes = [], set(), []
        for path in raw_files:
            if not is_valid_image(path):
                stats["corrupted"].append(str(path.relative_to(source)))
                continue
            digest = md5_of_file(path)
            if digest in seen_md5:
                stats["exact_duplicates"] += 1
                continue
            if args.near_dup_hamming > 0 and len(valid) < 2500:
                h = average_hash(path)
                if h is not None and any(hamming(h, k) <= args.near_dup_hamming for k in kept_hashes):
                    stats["near_duplicates"] += 1
                    seen_md5.add(digest)
                    continue
                if h is not None:
                    kept_hashes.append(h)
            seen_md5.add(digest)
            valid.append((path, digest))

        if len(valid) < args.min_per_class:
            stats["skipped_classes"].append({"class": class_name, "valid_images": len(valid)})
            print(f"[prepare] skip {class_name}: only {len(valid)} valid images")
            continue

        if args.max_per_class and len(valid) > args.max_per_class:
            valid = sorted(rng.sample(valid, args.max_per_class), key=lambda item: item[0].name)

        splits = collect_split(valid, ratios, rng)
        class_counts = {}
        for split, items in splits.items():
            dest_dir = out_dir / split / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for path, digest in items:
                dest = dest_dir / path.name
                if not dest.exists() or dest.stat().st_size != path.stat().st_size:
                    shutil.copy2(path, dest)
                manifest_rows.append(
                    {
                        "split": split,
                        "class_name": class_name,
                        "crop": crop,
                        "disease": disease,
                        "is_healthy": int(is_healthy),
                        "file_name": path.name,
                        "relative_path": f"{split}/{class_name}/{path.name}",
                        "md5": digest,
                    }
                )
            class_counts[split] = len(items)
            total[split] += len(items)

        stats["classes"][class_name] = {
            "crop": crop,
            "disease": disease,
            "is_healthy": is_healthy,
            "raw_images": len(raw_files),
            "valid_images": len(valid),
            "split_counts": class_counts,
        }
        print(f"[prepare] {class_name}: {class_counts}")

    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / "manifest.csv"
    import csv

    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    crops = sorted({v["crop"] for v in stats["classes"].values()})
    stats["summary"] = {
        "num_classes": len(stats["classes"]),
        "num_crops": len(crops),
        "crops": crops,
        "healthy_classes": sum(1 for v in stats["classes"].values() if v["is_healthy"]),
        "diseased_classes": sum(1 for v in stats["classes"].values() if not v["is_healthy"]),
        "images": dict(total),
        "total_images": int(sum(total.values())),
        "corrupted_removed": len(stats["corrupted"]),
        "exact_duplicates_removed": stats["exact_duplicates"],
        "near_duplicates_removed": stats["near_duplicates"],
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("[prepare] summary:", json.dumps(stats["summary"], indent=2))
    print(f"[prepare] manifest: {manifest_path}")
    print(f"[prepare] stats: {reports_dir / 'dataset_stats.json'}")


if __name__ == "__main__":
    main()
