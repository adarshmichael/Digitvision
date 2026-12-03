"""Automated 15-case pytest suite for DigitVision API, UI, and model persistence."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app import create_app
from ml.prep import BATCH_CSV_PATH, PIXEL_COLUMNS
from ml.train import METRICS_PATH, MODEL_PATH, predict_from_proba


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated Flask test client backed by a fresh temporary SQLite DB."""
    db_file = tmp_path / "test_digitvision.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    flask_app = create_app({"TESTING": True})
    with flask_app.test_client() as test_client:
        yield test_client


@pytest.fixture(scope="module")
def test_batch_df() -> pd.DataFrame:
    """Load the 360-row held-out test batch CSV."""
    return pd.read_csv(BATCH_CSV_PATH)


def _row_pixels(df: pd.DataFrame, idx: int) -> list[float]:
    return [float(v) for v in df.iloc[idx][PIXEL_COLUMNS].tolist()]


def test_01_clean_digit_7_high_confidence(client, test_batch_df):
    """Case 1: Clean digit 7 image returns digit 7 with High confidence."""
    seven_idx = int(test_batch_df.index[test_batch_df["label"] == 7][0])
    resp = client.post(
        "/api/predict",
        json={"image_id": "clean-7", "pixels": _row_pixels(test_batch_df, seven_idx)},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["digit"] == 7
    assert data["band"] == "High"
    assert data["confidence"] >= 0.90
    assert data["action"] == "Auto-accept the digit"
    assert len(data["top3"]) == 3


def test_02_hard_image_low_confidence(client, test_batch_df):
    """Case 2: Known hard test image (row 228) is routed to Low confidence band."""
    hard_pixels = _row_pixels(test_batch_df, 228)
    resp = client.post("/api/predict", json={"image_id": "hard-228", "pixels": hard_pixels})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["band"] == "Low"
    assert data["confidence"] < 0.60
    assert data["action"] == "Manual entry by a reviewer"


def test_03_blank_image_not_high(client):
    """Case 3: All-zero blank image must not be High confidence."""
    resp = client.post("/api/predict", json={"pixels": [0] * 64})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["band"] != "High"
    assert data["confidence"] < 0.90


def test_04_ten_pixels_returns_400(client):
    """Case 4: Payload with 10 pixels instead of 64 returns HTTP 400."""
    resp = client.post("/api/predict", json={"pixels": [0] * 10})
    assert resp.status_code == 400
    assert "64" in resp.get_json()["error"]


def test_05_empty_body_returns_400(client):
    """Case 5: Empty request body returns HTTP 400."""
    resp = client.post("/api/predict", data="", content_type="application/json")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_06_value_99_returns_400(client):
    """Case 6: Out-of-range pixel value 99 returns HTTP 400."""
    pixels = [0] * 64
    pixels[12] = 99
    resp = client.post("/api/predict", json={"pixels": pixels})
    assert resp.status_code == 400
    assert "0 and 16" in resp.get_json()["error"]


def test_07_non_numeric_returns_400(client):
    """Case 7: Non-numeric pixel value returns HTTP 400."""
    pixels = [0] * 64
    pixels[5] = "abc"
    resp = client.post("/api/predict", json={"pixels": pixels})
    assert resp.status_code == 400
    assert "numeric" in resp.get_json()["error"].lower()


def test_08_batch_csv_360_accuracy(client):
    """Case 8: Uploading 360-row test CSV returns total=360 and accuracy ~0.9889."""
    with open(BATCH_CSV_PATH, "rb") as fp:
        resp = client.post(
            "/api/predict_batch",
            data={"file": (fp, "digits_batch.csv")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["total"] == 360
    assert data["accuracy"] == pytest.approx(356 / 360, abs=1e-4)
    assert len(data["least_confident"]) == 10


def test_09_batch_bands_sum_to_360(client):
    """Case 9: Confidence band counts across 360-row CSV sum to exactly 360."""
    with open(BATCH_CSV_PATH, "rb") as fp:
        resp = client.post(
            "/api/predict_batch",
            data={"file": (fp, "digits_batch.csv")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    bands = resp.get_json()["band_summary"]
    assert set(bands.keys()) == {"High", "Medium", "Low"}
    assert sum(bands.values()) == 360


def test_10_batch_without_file_returns_400(client):
    """Case 10: Batch upload without a file returns HTTP 400."""
    resp = client.post("/api/predict_batch", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_11_batch_csv_20_columns_returns_400(client):
    """Case 11: CSV containing only 20 pixel columns returns HTTP 400."""
    cols = [f"p{i}" for i in range(20)]
    bad_df = pd.DataFrame([list(range(20))], columns=cols)
    csv_bytes = io.BytesIO(bad_df.to_csv(index=False).encode("utf-8"))
    resp = client.post(
        "/api/predict_batch",
        data={"file": (csv_bytes, "bad_20_cols.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "p0..p63" in resp.get_json()["error"]


def test_12_history_after_3_predictions(client, test_batch_df):
    """Case 12: /api/history returns 3 records after 3 single predictions."""
    for idx in range(3):
        res = client.post(
            "/api/predict",
            json={"image_id": f"hist-{idx}", "pixels": _row_pixels(test_batch_df, idx)},
        )
        assert res.status_code == 200

    hist_resp = client.get("/api/history")
    assert hist_resp.status_code == 200
    data = hist_resp.get_json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3
    assert [row["image_id"] for row in data["predictions"]] == ["hist-2", "hist-1", "hist-0"]


def test_13_same_image_twice_identical_confidence(client, test_batch_df):
    """Case 13: Submitting the same image twice produces identical confidence."""
    pixels = _row_pixels(test_batch_df, 10)
    r1 = client.post("/api/predict", json={"pixels": pixels}).get_json()
    r2 = client.post("/api/predict", json={"pixels": pixels}).get_json()
    assert r1["digit"] == r2["digit"]
    assert r1["confidence"] == r2["confidence"]


def test_14_reloaded_model_reproduces_test_accuracy(test_batch_df):
    """Case 14: Reloading saved joblib model reproduces stored test accuracy exactly."""
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as fp:
        metrics = json.load(fp)

    X_test = test_batch_df[PIXEL_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_batch_df["label"].to_numpy(dtype=int)
    preds, _, _ = predict_from_proba(model, X_test)
    reproduced_acc = float(np.mean(preds == y_test))
    assert reproduced_acc == pytest.approx(metrics["test_evaluation"]["accuracy"], abs=1e-6)


def test_15_all_five_pages_and_health_return_200(client):
    """Case 15: All UI pages and /health return HTTP 200."""
    for path in ("/", "/predict", "/recognise", "/batch", "/review", "/models", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected 200 for {path}, got {resp.status_code}"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok"}


def test_16_api_metrics_serves_precomputed_json(client):
    """GET /api/metrics returns models, threshold_tradeoff, and noise_robustness."""
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["selected_model_key"] == "svm_rbf"
    assert len(data["models"]) == 6
    assert len(data["threshold_tradeoff"]) == 50
    assert len(data["noise_robustness"]) == 11


def test_17_api_sample_returns_valid_64_pixels_and_label(client):
    """GET /api/sample returns a real 64-pixel test sample with true label."""
    resp = client.get("/api/sample")
    assert resp.status_code == 200
    assert "no-store" in resp.headers.get("Cache-Control", "")
    data = resp.get_json()
    assert len(data["pixels"]) == 64
    assert all(0 <= p <= 16 for p in data["pixels"])
    assert 0 <= data["true_label"] <= 9


def test_18_api_feedback_post_get_and_validation(client):
    """POST /api/feedback persists Yes/No feedback and validates bad payloads."""
    bad = client.post("/api/feedback", json={"predicted_digit": 12, "is_correct": True})
    assert bad.status_code == 400

    yes_resp = client.post(
        "/api/feedback",
        json={"predicted_digit": 7, "is_correct": True, "image_id": "fb-1"},
    )
    assert yes_resp.status_code == 201
    assert yes_resp.get_json()["is_correct"] is True

    no_resp = client.post(
        "/api/feedback",
        json={"predicted_digit": 8, "is_correct": False, "correct_digit": 6},
    )
    assert no_resp.status_code == 201
    assert no_resp.get_json()["correct_digit"] == 6

    get_resp = client.get("/api/feedback")
    assert get_resp.status_code == 200
    summary = get_resp.get_json()["summary"]
    assert summary == {"total": 2, "right": 1, "wrong": 1}


def test_19_api_review_workflow_filters_and_export(client, test_batch_df):
    """Low-confidence prediction creates Open review; POST /api/review updates status & exports CSV."""
    hard_pixels = _row_pixels(test_batch_df, 228)
    pred_resp = client.post("/api/predict", json={"image_id": "rev-hard", "pixels": hard_pixels})
    assert pred_resp.status_code == 200
    pred_data = pred_resp.get_json()
    assert pred_data["band"] == "Low"
    assert pred_data["review_id"] is not None

    list_open = client.get("/api/review?band=Low&status=Open")
    assert list_open.status_code == 200
    assert list_open.get_json()["total"] == 1
    assert list_open.get_json()["counts"]["Open"] == 1

    bad_filter = client.get("/api/review?band=Invalid")
    assert bad_filter.status_code == 400

    update_resp = client.post(
        "/api/review",
        json={"review_id": pred_data["review_id"], "corrected_digit": 1, "status": "Closed"},
    )
    assert update_resp.status_code == 200
    updated = update_resp.get_json()
    assert updated["status"] == "Closed"
    assert updated["corrected_digit"] == 1

    export_resp = client.get("/api/review/export")
    assert export_resp.status_code == 200
    csv_text = export_resp.get_data(as_text=True)
    assert "rev-hard" in csv_text
    assert ",1," in csv_text

