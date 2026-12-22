"""API tests. Run with: python -m pytest tests -q

The prediction tests need a trained model in models/. They are skipped when
no model file exists yet.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def _has_model() -> bool:
    return any((MODELS_DIR / f"{arch}_model" / "model.keras").exists() for arch in ("cnn", "mobilenet", "efficientnet"))


def _leaf_bytes(path=None, color=(60, 140, 60)) -> bytes:
    if path is not None and Path(path).is_file():
        return Path(path).read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("ok", "degraded")
    assert body["num_classes"] == 38
    assert body["num_crops"] == 14
    assert body["auth_mode"] in ("local", "firebase")


def test_config(client):
    res = client.get("/api/config")
    assert res.status_code == 200
    body = res.json()
    assert body["languages"] == ["en", "hi", "mr"]
    assert body["limits"]["max_upload_mb"] == 8


def test_crops(client):
    res = client.get("/api/crops?lang=en")
    assert res.status_code == 200
    crops = res.json()
    assert len(crops) == 14
    names = {c["crop"] for c in crops}
    assert {"Tomato", "Apple", "Potato", "Grape"} <= names
    total = sum(c["total_classes"] for c in crops)
    assert total == 38
    hi = client.get("/api/crops?lang=mr").json()
    tomato = next(c for c in hi if c["crop"] == "Tomato")
    assert tomato["name"] == "टोमॅटो"


def test_diseases_list_and_filter(client):
    res = client.get("/api/diseases?lang=en")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 38
    tomato = client.get("/api/diseases?lang=en&crop=Tomato").json()
    assert tomato["count"] == 10
    diseased = client.get("/api/diseases?lang=en&include_healthy=false").json()
    assert diseased["count"] == 26


def test_disease_detail_multilingual(client):
    res = client.get("/api/diseases/Tomato___Late_blight?lang=en")
    assert res.status_code == 200
    info = res.json()
    for field in ("description", "symptoms", "causes", "prevention", "organic_treatment", "chemical_treatment", "fertilizer"):
        assert info[field], f"missing {field}"
    assert info["is_healthy"] is False
    assert info["fallback_fields"] == []

    hi = client.get("/api/diseases/Tomato___Late_blight?lang=hi").json()
    assert hi["language"] == "hi"
    assert hi["crop"] == "टमाटर"
    assert hi["disease"] != info["disease"]
    assert hi["description"] != info["description"]

    mr = client.get("/api/diseases/Tomato___Late_blight?lang=mr").json()
    assert mr["crop"] == "टोमॅटो"

    bad_lang = client.get("/api/diseases/Tomato___Late_blight?lang=xx").json()
    assert bad_lang["language"] == "en"


def test_unknown_disease_404(client):
    res = client.get("/api/diseases/Not___A_class")
    assert res.status_code == 404


def test_predict_rejects_bad_upload(client):
    res = client.post("/api/predict", files={"file": ("note.txt", b"hello", "text/plain")}, data={"lang": "en"})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "UNSUPPORTED_FORMAT"

    res = client.post("/api/predict", files={"file": ("fake.jpg", b"not an image", "image/jpeg")}, data={"lang": "en"})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "CORRUPT_IMAGE"

    tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 120, 20)).save(tiny, format="PNG")
    res = client.post("/api/predict", files={"file": ("tiny.png", tiny.getvalue(), "image/png")})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "TOO_SMALL"


def test_predict_and_history(client, sample_leaf):
    if not _has_model():
        import pytest

        pytest.skip("No trained model available")
    content = _leaf_bytes(sample_leaf)
    name = "leaf.jpg"
    res = client.post("/api/predict", files={"file": (name, content, "image/jpeg")}, data={"lang": "en", "top_k": "3"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] in ("healthy", "diseased", "uncertain")
    assert len(body["predictions"]) == 3
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["id"] is not None
    assert body["model"]["architecture"] in ("cnn", "mobilenet", "efficientnet")

    pred_id = body["id"]
    img = client.get(f"/api/history/{pred_id}/image")
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/")

    pdf = client.get(f"/api/history/{pred_id}/report.pdf?lang=en")
    assert pdf.status_code == 200
    assert pdf.content[:4] == b"%PDF"

    history = client.get("/api/history?limit=5").json()
    assert any(item["id"] == pred_id for item in history["items"])

    dashboard = client.get("/api/dashboard").json()
    assert dashboard["total_predictions"] >= 1
    assert dashboard["total_classes"] == 38


def test_compare(client, sample_leaf):
    if not _has_model():
        import pytest

        pytest.skip("No trained model available")
    a = _leaf_bytes(sample_leaf)
    res = client.post(
        "/api/compare",
        files={"file_a": ("a.jpg", a, "image/jpeg"), "file_b": ("b.jpg", a, "image/jpeg")},
        data={"lang": "en"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    comparison = body["comparison"]
    assert len(comparison["notes"]) >= 1
    if body["image_a"]["status"] == "uncertain" or body["image_b"]["status"] == "uncertain":
        # Two identical uncertain images stay uncertain instead of forcing a class.
        assert comparison["same_class"] is False
        assert any("uncertain" in note.lower() for note in comparison["notes"])
    else:
        assert comparison["same_class"] is True


def test_model_performance(client):
    from backend.dependencies import get_prediction_service

    service = get_prediction_service()
    arch = service.resolve_active_architecture()
    if arch is None:
        res = client.get("/api/model-performance")
        assert res.status_code == 503
        return
    res = client.get("/api/model-performance")
    assert res.status_code == 200
    body = res.json()
    assert body["architecture"] == arch
    assert body["split"] == "test"
    assert 0.0 <= body["accuracy"] <= 1.0
    assert len(body["per_class"]) == 38
    assert len(body["confusion_matrix"]) == 38
    assert body["num_samples"] > 0
