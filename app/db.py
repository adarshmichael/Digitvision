"""SQLite persistence layer for DigitVision predictions, reviews, and user feedback."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_BANDS = ("High", "Medium", "Low")
VALID_REVIEW_STATUSES = ("Open", "Checked", "Closed")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT,
    digit INTEGER NOT NULL,
    confidence REAL NOT NULL,
    band TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER,
    image_id TEXT,
    pixels_json TEXT,
    predicted_digit INTEGER NOT NULL,
    corrected_digit INTEGER,
    confidence REAL NOT NULL,
    band TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER,
    image_id TEXT,
    predicted_digit INTEGER NOT NULL,
    is_correct INTEGER NOT NULL,
    correct_digit INTEGER,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with Row dictionary access."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path) -> None:
    """Ensure the SQLite database file, parent directory, and tables exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def _prediction_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "image_id": row["image_id"],
        "digit": int(row["digit"]),
        "confidence": float(row["confidence"]),
        "band": row["band"],
        "action": row["action"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def _review_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    pixels: Optional[List[float]] = None
    if row["pixels_json"]:
        try:
            pixels = json.loads(row["pixels_json"])
        except (TypeError, json.JSONDecodeError):
            pixels = None
    return {
        "id": int(row["id"]),
        "prediction_id": int(row["prediction_id"]) if row["prediction_id"] is not None else None,
        "image_id": row["image_id"],
        "pixels": pixels,
        "predicted_digit": int(row["predicted_digit"]),
        "corrected_digit": int(row["corrected_digit"]) if row["corrected_digit"] is not None else None,
        "confidence": float(row["confidence"]),
        "band": row["band"],
        "status": row["status"],
        "updated_at": row["updated_at"],
    }


def _feedback_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "prediction_id": int(row["prediction_id"]) if row["prediction_id"] is not None else None,
        "image_id": row["image_id"],
        "predicted_digit": int(row["predicted_digit"]),
        "is_correct": bool(row["is_correct"]),
        "correct_digit": int(row["correct_digit"]) if row["correct_digit"] is not None else None,
        "created_at": row["created_at"],
    }


def insert_prediction(
    db_path: str | Path,
    image_id: Optional[str],
    digit: int,
    confidence: float,
    band: str,
    action: str,
    status: str,
) -> Dict[str, Any]:
    """Insert a single prediction record using parameterised SQL and return it."""
    created_at = _utc_now()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (image_id, digit, confidence, band, action, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (image_id, int(digit), float(confidence), band, action, status, created_at),
        )
        conn.commit()
        row = conn.execute(
            """
            SELECT id, image_id, digit, confidence, band, action, status, created_at
            FROM predictions
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
    return _prediction_row_to_dict(row)


def get_recent_predictions(db_path: str | Path, limit: int = 20) -> List[Dict[str, Any]]:
    """Return up to `limit` latest predictions ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, image_id, digit, confidence, band, action, status, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [_prediction_row_to_dict(row) for row in rows]


def get_review_queue(db_path: str | Path, limit: int = 100) -> List[Dict[str, Any]]:
    """Return Medium and Low confidence predictions sorted by lowest confidence first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, image_id, digit, confidence, band, action, status, created_at
            FROM predictions
            WHERE band IN (?, ?)
            ORDER BY confidence ASC, id DESC
            LIMIT ?
            """,
            ("Medium", "Low", int(limit)),
        ).fetchall()
    return [_prediction_row_to_dict(row) for row in rows]


def update_prediction_review(
    db_path: str | Path,
    prediction_id: int,
    status: str,
    digit: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Update review status (and optionally corrected digit) for a prediction record."""
    with get_connection(db_path) as conn:
        if digit is None:
            conn.execute(
                "UPDATE predictions SET status = ? WHERE id = ?",
                (status, int(prediction_id)),
            )
        else:
            conn.execute(
                "UPDATE predictions SET status = ?, digit = ? WHERE id = ?",
                (status, int(digit), int(prediction_id)),
            )
        conn.commit()
        row = conn.execute(
            """
            SELECT id, image_id, digit, confidence, band, action, status, created_at
            FROM predictions
            WHERE id = ?
            """,
            (int(prediction_id),),
        ).fetchone()
    return _prediction_row_to_dict(row) if row is not None else None


def insert_review(
    db_path: str | Path,
    prediction_id: Optional[int],
    image_id: Optional[str],
    pixels: Optional[List[float]],
    predicted_digit: int,
    confidence: float,
    band: str,
    status: str = "Open",
    corrected_digit: Optional[int] = None,
) -> Dict[str, Any]:
    """Insert a review record in SQLite reviews table using parameterised SQL."""
    updated_at = _utc_now()
    pixels_json = json.dumps(pixels) if pixels is not None else None
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO reviews (
                prediction_id, image_id, pixels_json, predicted_digit,
                corrected_digit, confidence, band, status, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(prediction_id) if prediction_id is not None else None,
                image_id,
                pixels_json,
                int(predicted_digit),
                int(corrected_digit) if corrected_digit is not None else None,
                float(confidence),
                band,
                status,
                updated_at,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM reviews WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
    return _review_row_to_dict(row)


def list_reviews(
    db_path: str | Path,
    band: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 250,
) -> List[Dict[str, Any]]:
    """Query review items from SQLite filtered optionally by band and status."""
    clauses: List[str] = []
    params: List[Any] = []
    if band:
        clauses.append("band = ?")
        params.append(band)
    if status:
        clauses.append("status = ?")
        params.append(status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM reviews {where_sql} ORDER BY confidence ASC, id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [_review_row_to_dict(row) for row in rows]


def get_review_counts(db_path: str | Path) -> Dict[str, int]:
    """Return counts of Open, Checked, and Closed items in the reviews table."""
    counts = {s: 0 for s in VALID_REVIEW_STATUSES}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM reviews GROUP BY status"
        ).fetchall()
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] = int(row["cnt"])
    return counts


def update_review_item(
    db_path: str | Path,
    review_id: int,
    status: str,
    corrected_digit: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Update status and optionally corrected_digit on a review record."""
    updated_at = _utc_now()
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM reviews WHERE id = ?", (int(review_id),)).fetchone()
        if existing is None:
            return None

        if corrected_digit is not None:
            conn.execute(
                """
                UPDATE reviews
                SET status = ?, corrected_digit = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, int(corrected_digit), updated_at, int(review_id)),
            )
        else:
            conn.execute(
                """
                UPDATE reviews
                SET status = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, updated_at, int(review_id)),
            )

        if existing["prediction_id"] is not None:
            pred_status = f"{status}" if corrected_digit is None else f"{status} (digit {int(corrected_digit)})"
            if corrected_digit is not None:
                conn.execute(
                    "UPDATE predictions SET status = ?, digit = ? WHERE id = ?",
                    (pred_status, int(corrected_digit), int(existing["prediction_id"])),
                )
            else:
                conn.execute(
                    "UPDATE predictions SET status = ? WHERE id = ?",
                    (pred_status, int(existing["prediction_id"])),
                )

        conn.commit()
        updated = conn.execute("SELECT * FROM reviews WHERE id = ?", (int(review_id),)).fetchone()
    return _review_row_to_dict(updated)


def insert_feedback(
    db_path: str | Path,
    prediction_id: Optional[int],
    image_id: Optional[str],
    predicted_digit: int,
    is_correct: bool,
    correct_digit: Optional[int] = None,
) -> Dict[str, Any]:
    """Insert user right/wrong prediction feedback using parameterised SQL."""
    created_at = _utc_now()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO feedback (
                prediction_id, image_id, predicted_digit, is_correct, correct_digit, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                int(prediction_id) if prediction_id is not None else None,
                image_id,
                int(predicted_digit),
                1 if is_correct else 0,
                int(correct_digit) if correct_digit is not None else None,
                created_at,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM feedback WHERE id = ?", (cursor.lastrowid,)).fetchone()
    return _feedback_row_to_dict(row)


def list_feedback(db_path: str | Path, limit: int = 100) -> List[Dict[str, Any]]:
    """Return latest feedback records ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM feedback ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_feedback_row_to_dict(row) for row in rows]


def get_feedback_summary(db_path: str | Path) -> Dict[str, int]:
    """Return aggregate right/wrong feedback counts."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END), 0) AS right_count,
                COALESCE(SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END), 0) AS wrong_count
            FROM feedback
            """
        ).fetchone()
    return {
        "total": int(row["total"]),
        "right": int(row["right_count"]),
        "wrong": int(row["wrong_count"]),
    }
