"""Web UI and JSON API routes for DigitVision."""

from __future__ import annotations

import csv
import io

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    make_response,
    render_template,
    request,
    send_from_directory,
)

from app.db import (
    get_recent_predictions,
    list_reviews,
    update_prediction_review,
)
from app.services import NotFoundError, PredictionService, ValidationError
from ml.evaluate import REPORTS_DIR
from ml.prep import BATCH_CSV_PATH

bp = Blueprint("main", __name__)


def _service() -> PredictionService:
    return current_app.extensions["prediction_service"]


def _db_path() -> str:
    return str(current_app.config["DB_PATH"])


@bp.get("/health")
def health():
    """Health check endpoint for hosting providers and uptime monitors."""
    return jsonify({"status": "ok"}), 200


@bp.get("/favicon.ico")
def favicon():
    """Return empty 204 for browsers requesting /favicon.ico directly."""
    return ("", 204)


@bp.post("/api/predict")
def api_predict():
    """Classify a single 8x8 digit pixel array (64 values in 0-16) and persist to SQLite."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify({"error": "Please send a valid JSON object containing a 64-number 'pixels' array."}),
            400,
        )
    if "pixels" not in payload:
        return jsonify({"error": "Missing required 'pixels' array in request."}), 400

    try:
        result = _service().predict_single(
            db_path=_db_path(),
            pixels=payload["pixels"],
            image_id=payload.get("image_id"),
        )
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result), 200


@bp.post("/api/predict_batch")
def api_predict_batch():
    """Score an uploaded CSV file containing columns p0..p63 (and optional label)."""
    if "file" not in request.files:
        return jsonify({"error": "Please attach a CSV file under form field 'file'."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please choose a non-empty CSV file to score."}), 400

    try:
        result = _service().score_csv_file(uploaded.stream)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    response_payload = {
        "total": result["total"],
        "band_summary": result["band_summary"],
        "least_confident": result["least_confident"],
        "results": result["results"],
        "accuracy": result["accuracy"],
        "errors": result["errors"],
    }
    return jsonify(response_payload), 200


@bp.get("/api/history")
def api_history():
    """Return the 20 latest predictions stored in SQLite."""
    rows = get_recent_predictions(_db_path(), limit=20)
    return jsonify({"predictions": rows, "count": len(rows)}), 200


@bp.get("/api/metrics")
def api_metrics():
    """Serve precomputed model comparison, confusion matrix, noise, and threshold metrics."""
    return jsonify(_service().metrics), 200


@bp.get("/api/sample")
def api_sample():
    """Return a random 8x8 test image and true label from digits_batch.csv."""
    sample = _service().get_random_sample()
    resp = make_response(jsonify(sample), 200)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.route("/api/feedback", methods=["GET", "POST"])
def api_feedback():
    """Record or list user Yes/No accuracy feedback for predictions."""
    if request.method == "GET":
        return jsonify(_service().get_feedback_payload(_db_path())), 200

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Please send a valid JSON object for feedback."}), 400

    try:
        record = _service().record_feedback(_db_path(), payload)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(record), 201


@bp.route("/api/review", methods=["GET", "POST"])
def api_review_collection():
    """List or create/update human review items stored in the SQLite reviews table."""
    if request.method == "GET":
        band = request.args.get("band") or None
        status = request.args.get("status") or None
        try:
            payload = _service().get_reviews_payload(_db_path(), band=band, status=status)
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(payload), 200

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Please send a valid JSON object for the review decision."}), 400

    try:
        saved = _service().save_review(_db_path(), payload)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except NotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    return jsonify(saved), 200


@bp.post("/api/review/<int:prediction_id>")
def api_review_legacy_update(prediction_id: int):
    """Backwards-compatible route to confirm or override a prediction record by ID."""
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be JSON."}), 400

    action_type = payload.get("action_type", "confirm")
    corrected_digit = payload.get("digit")

    if action_type == "correct":
        if (
            isinstance(corrected_digit, bool)
            or not isinstance(corrected_digit, int)
            or not (0 <= corrected_digit <= 9)
        ):
            return jsonify({"error": "Digit must be an integer between 0 and 9."}), 400
        status = f"Corrected to {corrected_digit}"
        updated = update_prediction_review(
            _db_path(), prediction_id, status=status, digit=corrected_digit
        )
    else:
        updated = update_prediction_review(
            _db_path(), prediction_id, status="Verified by reviewer"
        )

    if updated is None:
        return jsonify({"error": f"Prediction #{prediction_id} was not found."}), 404
    return jsonify(updated), 200


@bp.get("/api/review/export")
def api_review_export():
    """Export SQLite review queue records as a CSV file."""
    rows = list_reviews(_db_path(), limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "review_id",
            "prediction_id",
            "image_id",
            "predicted_digit",
            "verified_digit",
            "confidence",
            "band",
            "status",
            "updated_at",
        ]
    )
    for row in rows:
        verified = row["corrected_digit"] if row["corrected_digit"] is not None else row["predicted_digit"]
        writer.writerow(
            [
                row["id"],
                row["prediction_id"] if row["prediction_id"] is not None else "",
                row["image_id"] or "",
                row["predicted_digit"],
                verified,
                row["confidence"],
                row["band"],
                row["status"],
                row["updated_at"],
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=digitvision_verified_reviews.csv"},
    )


@bp.get("/api/sample_batch")
def api_sample_batch():
    """Download the held-out 360-image test batch CSV."""
    return send_from_directory(
        BATCH_CSV_PATH.parent,
        BATCH_CSV_PATH.name,
        as_attachment=True,
        mimetype="text/csv",
    )


@bp.get("/reports/<path:filename>")
def report_asset(filename: str):
    """Serve generated PNG charts safely from the reports directory."""
    return send_from_directory(REPORTS_DIR, filename)


@bp.get("/")
def dashboard_page():
    """Render Home / Dashboard with animated counters, interactive doughnut chart, and filterable review preview."""
    summary = _service().get_dashboard_summary()
    recent = get_recent_predictions(_db_path(), limit=8)
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        summary=summary,
        recent=recent,
    )


@bp.get("/predict")
@bp.get("/recognise")
def predict_page():
    """Render Recognise page with freehand canvas, live 8x8 preprocessing preview, grid mode, and feedback."""
    summary = _service().get_dashboard_summary()
    return render_template(
        "predict.html",
        active_page="predict",
        clean_samples=summary["clean_samples"],
        hard_samples=summary["hard_samples"],
    )


@bp.get("/batch")
def batch_page():
    """Render Batch CSV scoring page with drag-and-drop upload, filters, and results export."""
    return render_template(
        "batch.html",
        active_page="batch",
    )


@bp.get("/review")
def review_page():
    """Render Review Queue page backed by SQLite reviews table + test-batch review candidates."""
    reviews_data = _service().get_reviews_payload(_db_path())
    summary = _service().get_dashboard_summary()
    return render_template(
        "review.html",
        active_page="review",
        reviews_data=reviews_data,
        batch_candidates=summary["review_candidates"],
    )


@bp.get("/models")
def models_page():
    """Render interactive Models analytics page with SVG/Canvas charts and live threshold/noise sliders."""
    service = _service()
    return render_template(
        "models.html",
        active_page="models",
        metrics=service.metrics,
    )


@bp.get("/about")
def about_page():
    """Render About page with project story, stack, limitations, and GitHub link."""
    return render_template(
        "about.html",
        active_page="about",
    )
