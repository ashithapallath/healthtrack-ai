"""Application factory."""
from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path

from flask import Flask

from app import storage
from app.services.predictor import Predictor
from app.services.symptoms import display_name

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger(__name__)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        MODEL_PATH=str(ROOT / "models" / "model.joblib"),
        DATABASE=str(ROOT / "healthtrack.db"),
        CSRF_ENABLED=True,
    )
    if test_config:
        app.config.update(test_config)

    # Load the model once at startup. If it is missing the app still starts and
    # shows the graceful "Unable to predict" error instead of crashing.
    try:
        app.extensions["predictor"] = Predictor.load(app.config["MODEL_PATH"])
    except Exception as exc:  # noqa: BLE001
        log.error("Could not load model from %s: %s. Run `python -m ml.train`.", app.config["MODEL_PATH"], exc)
        app.extensions["predictor"] = None

    app.teardown_appcontext(storage.close_db)
    app.jinja_env.filters["pretty"] = display_name

    from app.routes import bp
    app.register_blueprint(bp)
    return app
