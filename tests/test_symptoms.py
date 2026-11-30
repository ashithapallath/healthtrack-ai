import pytest

from app.services.symptoms import MAX_INPUT_LENGTH, MAX_SYMPTOMS, ValidationError, parse_symptoms

EMPTY = "Please enter at least one symptom"


@pytest.mark.parametrize("raw", ["", "   ", None, ",,", " , ; ", "!!!"])
def test_empty_inputs_rejected(raw):
    with pytest.raises(ValidationError, match=EMPTY):
        parse_symptoms(raw)


def test_normalises_and_splits():
    assert parse_symptoms("Sore Throat, FEVER; body-ache\nCough") == ["sore_throat", "fever", "body_ache", "cough"]


def test_deduplicates_keeping_order():
    assert parse_symptoms("fever, cough, Fever") == ["fever", "cough"]


def test_too_long_rejected():
    with pytest.raises(ValidationError, match="too long"):
        parse_symptoms("a" * (MAX_INPUT_LENGTH + 1))


def test_too_many_symptoms_rejected():
    raw = ",".join(f"s{i}" for i in range(MAX_SYMPTOMS + 1))
    with pytest.raises(ValidationError, match="at most"):
        parse_symptoms(raw)
