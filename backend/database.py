"""SQLite storage for prediction history and dashboard statistics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'local-user',
    language TEXT NOT NULL DEFAULT 'en',
    original_filename TEXT,
    stored_image TEXT,
    crop TEXT,
    disease TEXT,
    class_name TEXT,
    confidence REAL,
    is_healthy INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'uncertain',
    warning TEXT,
    model_architecture TEXT,
    top_k_json TEXT,
    quality_json TEXT,
    latency_ms REAL,
    image_sha256 TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions(class_name);
"""


def _connect(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path):
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def insert_prediction(db_path: Path, record: dict) -> int:
    payload = dict(record)
    payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    for key in ("top_k_json", "quality_json"):
        if key in payload and not isinstance(payload[key], str):
            payload[key] = json.dumps(payload[key], ensure_ascii=False)
    columns = ", ".join(payload.keys())
    placeholders = ", ".join(["?"] * len(payload))
    with _connect(db_path) as conn:
        cursor = conn.execute(f"INSERT INTO predictions ({columns}) VALUES ({placeholders})", list(payload.values()))
        conn.commit()
        return int(cursor.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    for key, default in (("top_k_json", "[]"), ("quality_json", "{}")):
        try:
            item[key.replace("_json", "")] = json.loads(item.get(key) or default)
        except (TypeError, ValueError):
            item[key.replace("_json", "")] = json.loads(default)
        item.pop(key, None)
    item["is_healthy"] = bool(item.get("is_healthy"))
    return item


def list_predictions(db_path: Path, limit: int = 20, offset: int = 0, user_id: str | None = None,
                     status: str | None = None, class_name: str | None = None) -> tuple[list, int]:
    where, params = [], []
    if user_id:
        where.append("user_id = ?")
        params.append(user_id)
    if status:
        where.append("status = ?")
        params.append(status)
    if class_name:
        where.append("class_name = ?")
        params.append(class_name)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    with _connect(db_path) as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM predictions {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM predictions {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
    return [_row_to_dict(row) for row in rows], int(total)


def get_prediction(db_path: Path, prediction_id: int):
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_prediction(db_path: Path, prediction_id: int) -> bool:
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        conn.commit()
    return cursor.rowcount > 0


def get_stats(db_path: Path, user_id: str | None = None) -> dict:
    where = "WHERE status != 'uncertain'" if True else ""
    params = []
    if user_id:
        params.append(user_id)
    prefix = "WHERE user_id = ?" if user_id else ""
    with _connect(db_path) as conn:
        total_predictions = conn.execute(f"SELECT COUNT(*) FROM predictions {prefix}", params).fetchone()[0]
        healthy = conn.execute(
            f"SELECT COUNT(*) FROM predictions WHERE is_healthy = 1 AND status != 'uncertain'"
            + (" AND user_id = ?" if user_id else ""),
            params,
        ).fetchone()[0]
        diseased = conn.execute(
            f"SELECT COUNT(*) FROM predictions WHERE is_healthy = 0 AND status != 'uncertain'"
            + (" AND user_id = ?" if user_id else ""),
            params,
        ).fetchone()[0]
        uncertain = conn.execute(
            f"SELECT COUNT(*) FROM predictions WHERE status = 'uncertain'" + (" AND user_id = ?" if user_id else ""),
            params,
        ).fetchone()[0]
        distribution_rows = conn.execute(
            "SELECT class_name, crop, disease, COUNT(*) AS count FROM predictions "
            "WHERE class_name IS NOT NULL AND status != 'uncertain' "
            + ("AND user_id = ? " if user_id else "")
            + "GROUP BY class_name, crop, disease ORDER BY count DESC LIMIT 15",
            params,
        ).fetchall()
        avg_conf = conn.execute(
            "SELECT AVG(confidence) FROM predictions WHERE confidence IS NOT NULL AND status != 'uncertain' "
            + ("AND user_id = ?" if user_id else ""),
            params,
        ).fetchone()[0]
    distribution = [
        {"class_name": r["class_name"], "crop": r["crop"], "disease": r["disease"], "count": r["count"]}
        for r in distribution_rows
    ]
    return {
        "total_predictions": int(total_predictions),
        "healthy_detections": int(healthy),
        "diseased_detections": int(diseased),
        "uncertain_detections": int(uncertain),
        "average_confidence": round(float(avg_conf), 4) if avg_conf is not None else None,
        "disease_distribution": distribution,
    }
