"""Parsing and validation of user-entered symptoms. No ML, no HTTP."""
from __future__ import annotations

import re

MAX_INPUT_LENGTH = 500
MAX_SYMPTOMS = 20
EMPTY_MESSAGE = "Please enter at least one symptom"


class ValidationError(ValueError):
    """Raised when user input is invalid. The message is safe to show to users."""


def normalize(symptom: str) -> str:
    """'Sore Throat ' -> 'sore_throat'. Anything that is not a letter/digit becomes '_'."""
    return re.sub(r"[^a-z0-9]+", "_", symptom.lower()).strip("_")


def parse_symptoms(raw: str | None) -> list[str]:
    """Split on commas/semicolons/newlines, normalise, de-duplicate (order kept)."""
    raw = (raw or "").strip()
    if not raw:
        raise ValidationError(EMPTY_MESSAGE)
    if len(raw) > MAX_INPUT_LENGTH:
        raise ValidationError(f"Input is too long (max {MAX_INPUT_LENGTH} characters)")

    cleaned = [normalize(part) for part in re.split(r"[,;\n]+", raw)]
    cleaned = [c for c in cleaned if c]
    if not cleaned:
        raise ValidationError(EMPTY_MESSAGE)

    unique = list(dict.fromkeys(cleaned))
    if len(unique) > MAX_SYMPTOMS:
        raise ValidationError(f"Please enter at most {MAX_SYMPTOMS} symptoms")
    return unique


def display_name(symptom: str) -> str:
    return symptom.replace("_", " ")
