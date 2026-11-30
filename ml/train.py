"""Train the symptom -> condition model.

Features: multi-hot encoding of symptoms (MultiLabelBinarizer).
Model:    multinomial LogisticRegression (gives usable predict_proba scores).

The saved model is trained on the TRAIN split only, so metrics computed by
ml/evaluate.py on the held-out test split are honest.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "symptoms.csv"
DEFAULT_MODEL = ROOT / "models" / "model.joblib"
RANDOM_STATE = 42


def load_xy(csv_path: Path = DEFAULT_CSV):
    """Return (list of symptom lists, Series of condition labels)."""
    df = pd.read_csv(csv_path).dropna()
    symptoms = [row.split("|") for row in df["symptoms"]]
    return symptoms, df["condition"]


def split_data(csv_path: Path = DEFAULT_CSV):
    """Encode and split. Returns (mlb, X_train, X_test, y_train, y_test)."""
    symptoms, y = load_xy(csv_path)
    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(symptoms)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return mlb, X_tr, X_te, y_tr, y_te


def train(csv_path: Path = DEFAULT_CSV, out_path: Path = DEFAULT_MODEL) -> Path:
    mlb, X_tr, _, y_tr, _ = split_data(csv_path)
    model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "vocab": list(mlb.classes_)}, out_path)
    return out_path


if __name__ == "__main__":
    path = train()
    print(f"Saved model to {path}")
