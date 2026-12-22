import os
import tempfile
from pathlib import Path

# Use a throwaway SQLite database and upload folder for tests.
_TMP = Path(tempfile.mkdtemp(prefix="crop_disease_tests_"))
os.environ.setdefault("DATABASE_PATH", str(_TMP / "test.db"))
os.environ.setdefault("STORAGE_DIR", str(_TMP / "storage"))
os.environ.setdefault("ACTIVE_MODEL", "best")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_leaf():
    """Path to a real PlantVillage test image, or None when the dataset is absent."""
    root = Path(__file__).resolve().parents[1] / "dataset" / "test"
    if not root.is_dir():
        return None
    for path in sorted(root.rglob("*.JPG")):
        return path
    return None
