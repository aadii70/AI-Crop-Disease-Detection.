"""Download the PlantVillage dataset (colour leaf images).

Source: https://huggingface.co/datasets/mohanty/PlantVillage  (CC BY-SA 3.0)
Paper : Mohanty, Hughes, Salathe (2016), Frontiers in Plant Science 7:1419

The download is about 2.1 GB. The script resumes a partial download, then
extracts only the `color/` images into dataset/raw/plantvillage/color/.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --zip-path C:/downloads/data.zip
    python scripts/download_dataset.py --extract-only
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
DEFAULT_RAW_DIR = PROJECT_ROOT / "dataset" / "raw" / "plantvillage"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def download_resumable(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "ai-crop-disease-detection/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        mode = "ab" if existing and response.status == 206 else "wb"
        total = response.headers.get("Content-Length")
        total = int(total) + existing if total and mode == "ab" else (int(total) if total else 0)
        downloaded = existing
        last_report = time.time()
        with open(dest, mode) as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if time.time() - last_report > 5:
                    pct = f" ({downloaded / total * 100:.1f}%)" if total else ""
                    print(f"  downloaded {downloaded / 1e6:.1f} MB{pct}", flush=True)
                    last_report = time.time()
    print(f"[download] saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def extract_color_images(zip_path, raw_dir):
    raw_dir = Path(raw_dir)
    color_dir = raw_dir / "color"
    color_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # Images can be stored as color/<class>/<file> or raw/color/<class>/<file>
        color_members = [
            n for n in names
            if (n.startswith("color/") or "/color/" in n) and Path(n).suffix in IMAGE_EXTENSIONS
        ]
        if not color_members:
            print("[extract] No 'color/' images found in the archive.")
            print("[extract] First 10 entries:", names[:10])
            return 0
        for member in color_members:
            # Keep only the part after 'color/': <class>/<file>
            relative = member.split("color/", 1)[1]
            target = color_dir / relative
            if target.exists() and target.stat().st_size == zf.getinfo(member).file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted += 1
    print(f"[extract] extracted {extracted} new images into {color_dir}")
    return extracted


def has_extracted_images(raw_dir):
    color_dir = Path(raw_dir) / "color"
    if not color_dir.is_dir():
        return False
    return any(p.suffix in IMAGE_EXTENSIONS for p in color_dir.rglob("*"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download PlantVillage colour images")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--zip-path", default=None, help="Use an already downloaded data.zip")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--keep-zip", action="store_true", help="Keep data.zip after extraction")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    zip_path = Path(args.zip_path) if args.zip_path else raw_dir / "data.zip"

    if has_extracted_images(raw_dir):
        print(f"[download] colour images already present in {raw_dir / 'color'}. Nothing to do.")
        return

    if not args.extract_only:
        download_resumable(args.url, zip_path)
    elif not zip_path.exists():
        sys.exit(f"Zip not found: {zip_path}")

    extract_color_images(zip_path, raw_dir)
    if not args.keep_zip and args.zip_path is None and zip_path.exists():
        zip_path.unlink()
        print(f"[download] removed {zip_path} to save disk space (use --keep-zip to keep it)")


if __name__ == "__main__":
    main()
