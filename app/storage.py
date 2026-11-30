"""SQLite persistence for saved results. All SQL is parameterised."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symptoms TEXT NOT NULL,
    predictions TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute(SCHEMA)
    return g.db


def close_db(_exc=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def save_result(symptoms: list[str], predictions: list[dict]) -> int:
    db = get_db()
    cur = db.execute(
        "INSERT INTO saved_results (symptoms, predictions, created_at) VALUES (?, ?, ?)",
        (json.dumps(symptoms), json.dumps(predictions), datetime.now(timezone.utc).isoformat(timespec="seconds")),
    )
    db.commit()
    return cur.lastrowid


def list_results() -> list[dict]:
    rows = get_db().execute(
        "SELECT id, symptoms, predictions, created_at FROM saved_results ORDER BY id DESC"
    ).fetchall()
    return [
        {
            "id": r["id"],
            "symptoms": json.loads(r["symptoms"]),
            "predictions": json.loads(r["predictions"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]
