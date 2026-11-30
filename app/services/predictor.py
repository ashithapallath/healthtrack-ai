"""Loads the trained model and turns symptoms into ranked condition predictions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np


class PredictionError(Exception):
    """Raised when no prediction can be made. Message is safe to show to users."""


NO_PREDICTION_MESSAGE = "Unable to predict conditions at this time"


@dataclass(frozen=True)
class Prediction:
    condition: str
    confidence: float  # percentage, 0-100

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor:
    def __init__(self, model, vocab: list[str]):
        self.model = model
        self.vocab = list(vocab)
        self._index = {symptom: i for i, symptom in enumerate(self.vocab)}

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["vocab"])

    def split_known(self, symptoms: list[str]) -> tuple[list[str], list[str]]:
        known = [s for s in symptoms if s in self._index]
        unknown = [s for s in symptoms if s not in self._index]
        return known, unknown

    def predict(self, symptoms: list[str], top_n: int = 3) -> tuple[list[Prediction], list[str]]:
        """Return (top_n predictions, unrecognised symptoms).

        Raises PredictionError if none of the symptoms are in the model vocabulary.
        """
        known, unknown = self.split_known(symptoms)
        if not known:
            raise PredictionError(NO_PREDICTION_MESSAGE)

        x = np.zeros((1, len(self.vocab)))
        for s in known:
            x[0, self._index[s]] = 1

        proba = self.model.predict_proba(x)[0]
        order = np.argsort(proba)[::-1][:top_n]
        predictions = [
            Prediction(str(self.model.classes_[i]), round(float(proba[i]) * 100, 1)) for i in order
        ]
        return predictions, unknown
