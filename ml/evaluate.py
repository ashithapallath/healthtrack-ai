"""Evaluate the saved model on the held-out test split.

Writes models/metrics.json with accuracy, top-3 accuracy and a per-class
report. NOTE: metrics on synthetic data are optimistic and have no clinical
meaning.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from ml.train import DEFAULT_CSV, DEFAULT_MODEL, ROOT, split_data

DEFAULT_METRICS = ROOT / "models" / "metrics.json"


def top_k_accuracy(model, X, y, k: int = 3) -> float:
    proba = model.predict_proba(X)
    top_k = np.argsort(proba, axis=1)[:, ::-1][:, :k]
    classes = model.classes_
    y = np.asarray(y)
    hits = [y[i] in classes[top_k[i]] for i in range(len(y))]
    return float(np.mean(hits))


def evaluate(csv_path: Path = DEFAULT_CSV, model_path: Path = DEFAULT_MODEL,
             out_path: Path = DEFAULT_METRICS) -> dict:
    _, _, X_te, _, y_te = split_data(csv_path)
    model = joblib.load(model_path)["model"]
    metrics = {
        "n_test": int(len(y_te)),
        "accuracy": round(float(accuracy_score(y_te, model.predict(X_te))), 4),
        "top3_accuracy": round(top_k_accuracy(model, X_te, y_te, 3), 4),
        "report": classification_report(y_te, model.predict(X_te), output_dict=True, zero_division=0),
        "caveat": "Synthetic data: metrics are optimistic and not clinically meaningful.",
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    m = evaluate()
    print(f"test rows: {m['n_test']}  accuracy: {m['accuracy']}  top-3 accuracy: {m['top3_accuracy']}")
    print(f"Wrote {DEFAULT_METRICS}")
