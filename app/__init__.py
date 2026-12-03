"""Flask application factory for DigitVision."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask

from app.db import init_db
from app.routes import bp
from app.services import PredictionService
from ml.prep import BATCH_CSV_PATH, PROJECT_ROOT
from ml.train import METRICS_PATH, MODEL_PATH


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Create and configure the DigitVision Flask application."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    default_db = str(PROJECT_ROOT / "instance" / "digitvision.db")
    db_path = os.environ.get("DB_PATH", default_db)

    app.config.from_mapping(
        DB_PATH=db_path,
        MODEL_PATH=os.environ.get("MODEL_PATH", str(MODEL_PATH)),
        METRICS_PATH=os.environ.get("METRICS_PATH", str(METRICS_PATH)),
        BATCH_CSV_PATH=os.environ.get("BATCH_CSV_PATH", str(BATCH_CSV_PATH)),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,  # 10 MB CSV upload cap
    )

    if test_config:
        app.config.update(test_config)

    init_db(app.config["DB_PATH"])

    service = PredictionService(
        model_path=Path(app.config["MODEL_PATH"]),
        metrics_path=Path(app.config["METRICS_PATH"]),
        batch_csv_path=Path(app.config["BATCH_CSV_PATH"]),
    )
    app.extensions["prediction_service"] = service

    app.register_blueprint(bp)
    return app
