"""Image validation, quality analysis and preprocessing for inference."""

from __future__ import annotations

import hashlib
import io
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MODEL_INPUT_SIZE = (224, 224)


class ImageValidationError(ValueError):
    """Raised when an uploaded file cannot be used for a prediction."""

    def __init__(self, code, message, status_code=400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_image_bytes(content: bytes, filename: str, settings):
    """Validate format, size, readability and quality.

    Returns (PIL.Image in RGB, quality_dict). Raises ImageValidationError.
    """
    if not content:
        raise ImageValidationError("EMPTY_FILE", "The uploaded file is empty.")

    extension = Path(filename or "").suffix.lower()
    if extension and extension not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported file type '{extension}'. Use JPG, PNG, WEBP or BMP.",
        )

    if len(content) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageValidationError(
            "FILE_TOO_LARGE",
            f"The file is larger than the {limit_mb:.0f} MB limit.",
            status_code=413,
        )

    try:
        with Image.open(io.BytesIO(content)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()
        if image_format and image_format not in SUPPORTED_FORMATS:
            raise ImageValidationError(
                "UNSUPPORTED_FORMAT",
                f"Unsupported image format '{image_format}'. Use JPG, PNG, WEBP or BMP.",
            )
        image = Image.open(io.BytesIO(content))
        image.load()
        image = ImageOps.exif_transpose(image).convert("RGB")
    except ImageValidationError:
        raise
    except Exception:
        raise ImageValidationError("CORRUPT_IMAGE", "The file is not a valid or readable image.")

    width, height = image.size
    if min(width, height) < settings.min_image_dimension:
        raise ImageValidationError(
            "TOO_SMALL",
            f"The image is {width}x{height} pixels. Use an image of at least "
            f"{settings.min_image_dimension}x{settings.min_image_dimension} pixels.",
        )

    quality = analyze_quality(image, settings)
    return image, quality


def analyze_quality(image: Image.Image, settings) -> dict:
    """Compute simple, explainable quality checks (brightness and blur)."""
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings = []
    is_blurry = blur_score < settings.blur_threshold
    is_dark = brightness < settings.low_brightness
    is_bright = brightness > settings.high_brightness
    if is_blurry:
        warnings.append(
            "The image looks blurry or has very little detail. Hold the camera steady and take a sharper photo."
        )
    if is_dark:
        warnings.append("The image is too dark. Take the photo in good daylight.")
    if is_bright:
        warnings.append("The image is too bright or overexposed. Avoid direct glare on the leaf.")

    return {
        "width": int(image.size[0]),
        "height": int(image.size[1]),
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 2),
        "is_blurry": bool(is_blurry),
        "is_too_dark": bool(is_dark),
        "is_too_bright": bool(is_bright),
        "warnings": warnings,
    }


def preprocess_image(image: Image.Image, target_size=MODEL_INPUT_SIZE) -> np.ndarray:
    """Resize and return a batched float32 array in [0, 255]: (1, H, W, 3).

    Every model in this project includes its own Rescaling layer, so the raw
    pixel range is passed through unchanged.
    """
    resized = image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def sha256_hex(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def save_upload_image(content: bytes, original_filename: str, uploads_dir: Path) -> tuple[str, Path]:
    """Store the uploaded image under a safe random name. Returns (stored_name, path)."""
    extension = Path(original_filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        extension = ".jpg"
    stored_name = f"{uuid.uuid4().hex}{extension}"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    path = uploads_dir / stored_name
    path.write_bytes(content)
    return stored_name, path
