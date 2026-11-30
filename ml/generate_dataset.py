"""Generate a reproducible MOCK dataset of symptoms -> conditions.

Each condition has a typical symptom profile. For every row we keep each
profile symptom with probability KEEP_PROB and add 0-2 random "noise"
symptoms. Profiles overlap on purpose (fever, fatigue, headache, ...) so the
model's confidence scores are not trivially 100%.

THIS DATA IS SYNTHETIC. It is not medical data.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "symptoms.csv"

PROFILES: dict[str, list[str]] = {
    "Common Cold": ["cough", "sore_throat", "runny_nose", "sneezing", "fatigue", "mild_fever", "congestion"],
    "Influenza": ["fever", "body_ache", "fatigue", "cough", "chills", "headache", "sore_throat"],
    "Migraine": ["headache", "nausea", "light_sensitivity", "dizziness", "blurred_vision", "vomiting"],
    "Gastroenteritis": ["nausea", "vomiting", "diarrhea", "stomach_pain", "fever", "dehydration"],
    "Allergic Rhinitis": ["sneezing", "runny_nose", "itchy_eyes", "congestion", "watery_eyes"],
    "Anemia": ["fatigue", "dizziness", "pale_skin", "shortness_of_breath", "headache", "cold_hands"],
    "Asthma": ["shortness_of_breath", "wheezing", "chest_tightness", "cough", "fatigue"],
    "Urinary Tract Infection": ["painful_urination", "frequent_urination", "lower_abdominal_pain", "fever", "cloudy_urine"],
    "Dengue": ["high_fever", "headache", "body_ache", "rash", "nausea", "joint_pain", "fatigue"],
    "Hypertension": ["headache", "dizziness", "blurred_vision", "chest_pain", "shortness_of_breath", "nosebleed"],
}

KEEP_PROB = 0.75
ROWS_PER_CONDITION = 80
ALL_SYMPTOMS = sorted({s for symptoms in PROFILES.values() for s in symptoms})


def make_row(profile: list[str], rng: random.Random) -> str:
    kept = [s for s in profile if rng.random() < KEEP_PROB]
    noise = rng.sample(ALL_SYMPTOMS, k=rng.randint(0, 2))
    return "|".join(sorted(set(kept + noise)))


def generate(out: Path = DEFAULT_OUT, rows_per_condition: int = ROWS_PER_CONDITION, seed: int = 42) -> int:
    rng = random.Random(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["symptoms", "condition"])
        for condition, profile in PROFILES.items():
            for _ in range(rows_per_condition):
                row = make_row(profile, rng)
                if row:  # skip empty rows
                    writer.writerow([row, condition])
                    count += 1
    return count


if __name__ == "__main__":
    n = generate()
    print(f"Wrote {n} rows to {DEFAULT_OUT}")
