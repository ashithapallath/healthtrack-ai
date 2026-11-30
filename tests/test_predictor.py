import pytest

from app.services.predictor import PredictionError, Predictor


@pytest.fixture
def predictor(model_path):
    return Predictor.load(model_path)


def test_returns_three_predictions_with_valid_confidences(predictor):
    preds, unknown = predictor.predict(["fever", "cough", "headache"])
    assert len(preds) == 3 and unknown == []
    assert all(0 <= p.confidence <= 100 for p in preds)
    assert sum(p.confidence for p in preds) <= 100.5  # rounding tolerance
    assert preds[0].confidence >= preds[1].confidence >= preds[2].confidence


def test_sensible_top_prediction(predictor):
    preds, _ = predictor.predict(["wheezing", "chest_tightness", "shortness_of_breath"])
    assert preds[0].condition == "Asthma"


def test_all_unknown_raises(predictor):
    with pytest.raises(PredictionError, match="Unable to predict conditions at this time"):
        predictor.predict(["asdfgh", "qwerty"])


def test_mixed_known_and_unknown(predictor):
    preds, unknown = predictor.predict(["fever", "asdfgh"])
    assert unknown == ["asdfgh"] and len(preds) == 3
