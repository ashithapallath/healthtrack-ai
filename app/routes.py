"""HTTP layer only: parse request -> call services -> render. No ML logic here."""
from __future__ import annotations

import logging
import secrets

from flask import Blueprint, abort, current_app, redirect, render_template, request, session, url_for

from app import storage
from app.services.predictor import NO_PREDICTION_MESSAGE, PredictionError
from app.services.symptoms import ValidationError, parse_symptoms

bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)


def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


@bp.app_context_processor
def inject_helpers():
    return {"csrf_token": csrf_token}


@bp.before_request
def check_csrf():
    if request.method == "POST" and current_app.config["CSRF_ENABLED"]:
        sent = request.form.get("csrf_token", "")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            abort(400, "Invalid or missing CSRF token")


def _known_symptoms() -> list[str]:
    predictor = current_app.extensions.get("predictor")
    return sorted(predictor.vocab) if predictor else []


def _form(error: str | None = None, value: str = "", status: int = 200):
    return render_template("index.html", error=error, value=value, known=_known_symptoms()), status


def _run_prediction(symptoms: list[str]):
    """Return (predictions, unknown). Raises PredictionError on any failure."""
    predictor = current_app.extensions.get("predictor")
    if predictor is None:
        raise PredictionError(NO_PREDICTION_MESSAGE)
    try:
        return predictor.predict(symptoms, top_n=3)
    except PredictionError:
        raise
    except Exception:  # unexpected model failure: log it, show a safe message
        log.exception("Unexpected error during prediction")
        raise PredictionError(NO_PREDICTION_MESSAGE)


@bp.get("/")
def index():
    return _form()


@bp.post("/predict")
def predict():
    raw = request.form.get("symptoms", "")
    try:
        symptoms = parse_symptoms(raw)
    except ValidationError as exc:
        return _form(str(exc), raw, 400)

    try:
        predictions, unknown = _run_prediction(symptoms)
    except PredictionError as exc:
        return _form(str(exc), raw, 422)

    return render_template(
        "results.html", symptoms=symptoms, predictions=predictions, unknown=unknown, saved=False
    )


@bp.post("/save")
def save():
    # Re-run the prediction server-side instead of trusting client-posted results.
    try:
        symptoms = parse_symptoms(request.form.get("symptoms", ""))
        predictions, unknown = _run_prediction(symptoms)
    except ValidationError as exc:
        return _form(str(exc), "", 400)
    except PredictionError as exc:
        return _form(str(exc), "", 422)

    storage.save_result(symptoms, [p.to_dict() for p in predictions])
    return render_template(
        "results.html", symptoms=symptoms, predictions=predictions, unknown=unknown, saved=True
    )


@bp.get("/saved")
def saved():
    return render_template("saved.html", results=storage.list_results())
