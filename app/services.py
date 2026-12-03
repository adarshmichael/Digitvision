"""Inference, validation, batch scoring, review, feedback, and analytics services."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from app.db import (
    VALID_BANDS,
    VALID_REVIEW_STATUSES,
    get_feedback_summary,
    get_review_counts,
    insert_feedback,
    insert_prediction,
    insert_review,
    list_feedback,
    list_reviews,
    update_review_item,
)
from ml.prep import BATCH_CSV_PATH, PIXEL_COLUMNS
from ml.train import (
    CONFIDENCE_BANDS,
    METRICS_PATH,
    MODEL_PATH,
    classify_confidence,
    predict_from_proba,
)


class ValidationError(ValueError):
    """Raised when API inputs fail schema or range validation."""


class NotFoundError(LookupError):
    """Raised when a requested database record does not exist."""


def validate_pixels(pixels: Any) -> np.ndarray:
    """Validate that `pixels` is a 64-element list of finite numbers in [0, 16]."""
    if not isinstance(pixels, list):
        raise ValidationError("Please provide 'pixels' as an array of 64 numbers.")
    if len(pixels) != 64:
        raise ValidationError(f"Expected exactly 64 pixel values, got {len(pixels)}.")

    cleaned: List[float] = []
    for idx, raw in enumerate(pixels):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValidationError(
                f"Pixel at index {idx} must be a numeric value between 0 and 16 (got {raw!r})."
            )
        val = float(raw)
        if not math.isfinite(val):
            raise ValidationError(f"Pixel at index {idx} must be a finite number.")
        if val < 0.0 or val > 16.0:
            raise ValidationError(
                f"Pixel at index {idx} must be between 0 and 16 (got {val})."
            )
        cleaned.append(val)

    return np.asarray(cleaned, dtype=np.float64)


def clean_image_id(image_id: Any) -> Optional[str]:
    """Normalize optional image_id into a trimmed string or None."""
    if image_id is None:
        return None
    if not isinstance(image_id, (str, int, float)) or isinstance(image_id, bool):
        raise ValidationError("Field 'image_id' must be a string or number.")
    text = str(image_id).strip()
    if not text:
        return None
    if len(text) > 120:
        raise ValidationError("Field 'image_id' must be at most 120 characters.")
    return text


def validate_digit(value: Any, field_name: str = "digit") -> int:
    """Validate an integer digit label in 0..9."""
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 9):
        raise ValidationError(f"Field '{field_name}' must be an integer between 0 and 9.")
    return int(value)


class PredictionService:
    """Singleton-per-app ML inference and analytics service loaded once at startup."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
        batch_csv_path: Path = BATCH_CSV_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.batch_csv_path = Path(batch_csv_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run `python -m ml.train` first."
            )
        self.model = joblib.load(self.model_path)
        self.classes = np.asarray(getattr(self.model, "classes_", np.arange(10)), dtype=int)
        self.metrics: Dict[str, Any] = self._load_metrics()
        self._dashboard_cache: Optional[Dict[str, Any]] = None
        self._batch_df_cache: Optional[pd.DataFrame] = None

    def _load_metrics(self) -> Dict[str, Any]:
        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        return {}

    def _get_batch_df(self) -> pd.DataFrame:
        if self._batch_df_cache is None:
            if not self.batch_csv_path.exists():
                raise FileNotFoundError(
                    f"Test batch CSV not found at {self.batch_csv_path}. Run `python -m ml.prep` first."
                )
            self._batch_df_cache = pd.read_csv(self.batch_csv_path)
        return self._batch_df_cache

    def predict_single(
        self,
        db_path: str | Path,
        pixels: Any,
        image_id: Any = None,
    ) -> Dict[str, Any]:
        """Validate pixels, run argmax(predict_proba), persist to SQLite, and return result."""
        arr = validate_pixels(pixels)
        normalized_id = clean_image_id(image_id)

        preds, confs, probas = predict_from_proba(self.model, arr.reshape(1, -1))
        digit = int(preds[0])
        confidence = float(confs[0])
        proba_row = probas[0]

        band, action = classify_confidence(confidence)
        status = "Auto-accepted" if band == "High" else "Pending review"

        top_indices = np.argsort(proba_row)[::-1][:3]
        top3 = [
            {
                "digit": int(self.classes[idx]),
                "probability": round(float(proba_row[idx]), 6),
            }
            for idx in top_indices
        ]

        stored = insert_prediction(
            db_path=db_path,
            image_id=normalized_id,
            digit=digit,
            confidence=round(confidence, 6),
            band=band,
            action=action,
            status=status,
        )

        review_id: Optional[int] = None
        if band in ("Medium", "Low"):
            review_row = insert_review(
                db_path=db_path,
                prediction_id=stored["id"],
                image_id=stored["image_id"],
                pixels=[round(float(v), 2) for v in arr],
                predicted_digit=digit,
                confidence=round(confidence, 6),
                band=band,
                status="Open",
            )
            review_id = review_row["id"]

        return {
            "id": stored["id"],
            "review_id": review_id,
            "image_id": stored["image_id"],
            "digit": digit,
            "confidence": round(confidence, 6),
            "band": band,
            "action": action,
            "status": status,
            "top3": top3,
            "created_at": stored["created_at"],
        }

    def score_batch_dataframe(
        self,
        df: pd.DataFrame,
        include_pixels: bool = False,
    ) -> Dict[str, Any]:
        """Validate a DataFrame with p0..p63 (and optional label) and score all rows."""
        if df.empty:
            raise ValidationError("The CSV file has no data rows.")

        missing_cols = [col for col in PIXEL_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValidationError(
                f"Invalid CSV columns: expected p0..p63 (missing {len(missing_cols)} columns, "
                f"starting with {missing_cols[:3]})."
            )

        numeric_df = pd.DataFrame(index=df.index)
        for col in PIXEL_COLUMNS:
            series = pd.to_numeric(df[col], errors="coerce")
            if series.isna().any():
                raise ValidationError(f"Column '{col}' contains non-numeric or blank values.")
            vals = series.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValidationError(f"Column '{col}' contains infinite or invalid numbers.")
            if np.any((vals < 0.0) | (vals > 16.0)):
                raise ValidationError(f"Column '{col}' contains values outside the 0-16 range.")
            numeric_df[col] = vals

        X = numeric_df.to_numpy(dtype=np.float64)
        preds, confs, _ = predict_from_proba(self.model, X)

        has_labels = "label" in df.columns
        labels_arr: Optional[np.ndarray] = None
        if has_labels:
            label_series = pd.to_numeric(df["label"], errors="coerce")
            if label_series.isna().any():
                raise ValidationError("Column 'label' contains non-numeric or missing values.")
            labels_arr = label_series.to_numpy(dtype=int)

        band_summary = {"High": 0, "Medium": 0, "Low": 0}
        compact_rows: List[Dict[str, Any]] = []
        pixel_rows: List[Dict[str, Any]] = []

        for idx in range(len(df)):
            digit = int(preds[idx])
            conf = float(confs[idx])
            band, action = classify_confidence(conf)
            band_summary[band] += 1

            base_entry: Dict[str, Any] = {
                "row_index": int(idx),
                "digit": digit,
                "confidence": round(conf, 6),
                "band": band,
                "action": action,
            }
            if labels_arr is not None:
                true_label = int(labels_arr[idx])
                base_entry["true_label"] = true_label
                base_entry["correct"] = bool(digit == true_label)

            compact_rows.append(base_entry)

            if include_pixels:
                rich_entry = dict(base_entry)
                rich_entry["pixels"] = [round(float(v), 2) for v in X[idx]]
                pixel_rows.append(rich_entry)

        source_for_least = pixel_rows if include_pixels else compact_rows
        least_confident = sorted(source_for_least, key=lambda item: item["confidence"])[:10]

        accuracy: Optional[float] = None
        errors: Optional[int] = None
        if labels_arr is not None:
            correct_count = int(np.sum(preds == labels_arr))
            total = len(df)
            accuracy = round(float(correct_count / total), 6)
            errors = int(total - correct_count)

        return {
            "total": int(len(df)),
            "band_summary": band_summary,
            "least_confident": least_confident,
            "results": compact_rows,
            "accuracy": accuracy,
            "errors": errors,
            "all_scored": pixel_rows if include_pixels else None,
        }

    def score_csv_file(self, file_storage: Any) -> Dict[str, Any]:
        """Parse an uploaded CSV file and return batch scoring results."""
        try:
            df = pd.read_csv(file_storage)
        except Exception as exc:
            raise ValidationError(f"Could not read that CSV file: {exc}") from exc
        return self.score_batch_dataframe(df, include_pixels=True)

    def get_random_sample(self) -> Dict[str, Any]:
        """Return a random 8x8 test image and its true label from digits_batch.csv."""
        df = self._get_batch_df()
        row_index = random.randrange(len(df))
        row = df.iloc[row_index]
        pixels = [float(row[col]) for col in PIXEL_COLUMNS]
        true_label = int(row["label"]) if "label" in df.columns else None
        return {
            "row_index": int(row_index),
            "image_id": f"test-sample-{row_index}",
            "pixels": pixels,
            "true_label": true_label,
        }

    def record_feedback(self, db_path: str | Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and store user Yes/No feedback for a recognition prediction."""
        if "predicted_digit" not in payload:
            raise ValidationError("Field 'predicted_digit' is required.")
        predicted_digit = validate_digit(payload["predicted_digit"], "predicted_digit")

        is_correct = payload.get("is_correct")
        if not isinstance(is_correct, bool):
            raise ValidationError("Field 'is_correct' must be true or false.")

        correct_digit: Optional[int] = None
        if payload.get("correct_digit") is not None:
            correct_digit = validate_digit(payload["correct_digit"], "correct_digit")
        elif is_correct:
            correct_digit = predicted_digit

        prediction_id = payload.get("prediction_id")
        if prediction_id is not None:
            if isinstance(prediction_id, bool) or not isinstance(prediction_id, int) or prediction_id <= 0:
                raise ValidationError("Field 'prediction_id' must be a positive integer.")

        image_id = clean_image_id(payload.get("image_id"))

        record = insert_feedback(
            db_path=db_path,
            prediction_id=prediction_id,
            image_id=image_id,
            predicted_digit=predicted_digit,
            is_correct=is_correct,
            correct_digit=correct_digit,
        )
        return record

    def get_feedback_payload(self, db_path: str | Path) -> Dict[str, Any]:
        """Return recent feedback entries and summary stats."""
        return {
            "feedback": list_feedback(db_path, limit=100),
            "summary": get_feedback_summary(db_path),
        }

    def get_reviews_payload(
        self,
        db_path: str | Path,
        band: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate filter parameters and return SQLite reviews + counts."""
        if band and band not in VALID_BANDS:
            raise ValidationError(f"Band filter must be one of {', '.join(VALID_BANDS)}.")
        if status and status not in VALID_REVIEW_STATUSES:
            raise ValidationError(f"Status filter must be one of {', '.join(VALID_REVIEW_STATUSES)}.")

        rows = list_reviews(db_path, band=band, status=status)
        counts = get_review_counts(db_path)
        return {
            "reviews": rows,
            "counts": counts,
            "total": len(rows),
        }

    def save_review(self, db_path: str | Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Create or update a review record in SQLite."""
        status = payload.get("status", "Checked")
        if status not in VALID_REVIEW_STATUSES:
            raise ValidationError(
                f"Status must be one of {', '.join(VALID_REVIEW_STATUSES)}."
            )

        corrected_digit: Optional[int] = None
        if payload.get("corrected_digit") is not None and payload.get("corrected_digit") != "":
            corrected_digit = validate_digit(payload["corrected_digit"], "corrected_digit")

        review_id = payload.get("review_id")
        if review_id is not None:
            if isinstance(review_id, bool) or not isinstance(review_id, int) or review_id <= 0:
                raise ValidationError("Field 'review_id' must be a positive integer.")
            updated = update_review_item(
                db_path=db_path,
                review_id=review_id,
                status=status,
                corrected_digit=corrected_digit,
            )
            if updated is None:
                raise NotFoundError(f"Review #{review_id} was not found.")
            return updated

        # Creating a new review record (e.g., reviewing a test batch candidate or API submission)
        if "predicted_digit" not in payload:
            raise ValidationError("Field 'predicted_digit' is required when creating a review.")
        predicted_digit = validate_digit(payload["predicted_digit"], "predicted_digit")

        confidence = payload.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValidationError("Field 'confidence' must be a number between 0 and 1.")
        conf_val = float(confidence)
        if not math.isfinite(conf_val) or conf_val < 0.0 or conf_val > 1.0:
            raise ValidationError("Field 'confidence' must be between 0 and 1.")

        band = payload.get("band")
        if band is None:
            band, _ = classify_confidence(conf_val)
        elif band not in VALID_BANDS:
            raise ValidationError(f"Field 'band' must be one of {', '.join(VALID_BANDS)}.")

        pixels_list: Optional[List[float]] = None
        if payload.get("pixels") is not None:
            arr = validate_pixels(payload["pixels"])
            pixels_list = [round(float(v), 2) for v in arr]

        image_id = clean_image_id(payload.get("image_id"))
        prediction_id = payload.get("prediction_id")
        if prediction_id is not None:
            if isinstance(prediction_id, bool) or not isinstance(prediction_id, int) or prediction_id <= 0:
                raise ValidationError("Field 'prediction_id' must be a positive integer.")

        return insert_review(
            db_path=db_path,
            prediction_id=prediction_id,
            image_id=image_id,
            pixels=pixels_list,
            predicted_digit=predicted_digit,
            confidence=round(conf_val, 6),
            band=band,
            status=status,
            corrected_digit=corrected_digit if corrected_digit is not None else predicted_digit,
        )

    def get_dashboard_summary(self) -> Dict[str, Any]:
        """Score the held-out 360-image test batch for Dashboard, Review candidates, and Samples."""
        if self._dashboard_cache is not None:
            return self._dashboard_cache

        df = self._get_batch_df()
        scored = self.score_batch_dataframe(df, include_pixels=True)
        total = scored["total"]
        band_summary = scored["band_summary"]
        band_percentages = {
            band: round((count / total) * 100.0, 1) if total else 0.0
            for band, count in band_summary.items()
        }

        all_rows = scored["all_scored"] or []
        review_candidates = sorted(
            [row for row in all_rows if row["band"] in ("Medium", "Low")],
            key=lambda item: item["confidence"],
        )

        # Curate representative rows for each band so Dashboard doughnut click filtering works interactively
        band_preview_items: Dict[str, List[Dict[str, Any]]] = {
            "Low": review_candidates[:12],
            "Medium": [row for row in review_candidates if row["band"] == "Medium"][:12],
            "High": sorted(
                [row for row in all_rows if row["band"] == "High"],
                key=lambda item: item["confidence"],
            )[:12],
        }

        clean_samples: List[Dict[str, Any]] = []
        for digit in range(10):
            match = next(
                (
                    row
                    for row in all_rows
                    if row.get("true_label") == digit and row["band"] == "High" and row.get("correct")
                ),
                None,
            )
            if match:
                clean_samples.append(
                    {
                        "id": f"clean-{digit}",
                        "label": f"Clean Digit {digit} ({match['confidence'] * 100:.1f}%)",
                        "pixels": match["pixels"],
                        "true_label": match.get("true_label"),
                    }
                )

        hard_samples: List[Dict[str, Any]] = []
        for idx, row in enumerate(review_candidates[:4], start=1):
            hard_samples.append(
                {
                    "id": f"hard-{idx}",
                    "label": (
                        f"Hard Case #{row['row_index']} "
                        f"(True {row.get('true_label')}, Pred {row['digit']}, {row['confidence'] * 100:.1f}%)"
                    ),
                    "pixels": row["pixels"],
                    "true_label": row.get("true_label"),
                }
            )

        summary = {
            "total": total,
            "accuracy": scored["accuracy"],
            "errors": scored["errors"],
            "band_summary": band_summary,
            "band_percentages": band_percentages,
            "confidence_bands": CONFIDENCE_BANDS,
            "review_candidates": review_candidates,
            "band_preview_items": band_preview_items,
            "clean_samples": clean_samples,
            "hard_samples": hard_samples,
            "least_confident": scored["least_confident"],
        }
        self._dashboard_cache = summary
        return summary
