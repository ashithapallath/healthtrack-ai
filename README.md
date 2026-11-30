# HealthTrack AI

A small Flask web app where a patient enters symptoms and gets the top 3 possible conditions with confidence scores, using a scikit-learn model trained on a **synthetic** dataset. Results can be saved and listed.

> **Disclaimer:** informational only, not medical advice. The model is trained on mock data and has no clinical validity.

## Quick start

Requires Python 3.10+.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m ml.generate_dataset     # writes data/symptoms.csv
python -m ml.train                # writes models/model.joblib
python -m ml.evaluate             # writes models/metrics.json (optional)

cp .env.example .env              # optional; set SECRET_KEY (or export it)
flask --app app run               # http://127.0.0.1:5000
```

Run tests: `python -m pytest -q`

## How to use


1. Open http://127.0.0.1:5000, type symptoms separated by commas (or click the chips), and press **Check conditions**.
2. The results page shows the top 3 conditions with confidence bars. Press **Save results** to store them.
3. **Saved results** lists everything saved so far.

<img width="945" height="425" alt="healthtrack1" src="https://github.com/user-attachments/assets/ebf7df1b-32bf-4608-a114-8f93db7d1c84" />


**Example input:** `fever, body ache, chills`

<img width="931" height="460" alt="healthtrack2" src="https://github.com/user-attachments/assets/709f1ea5-0338-41eb-9823-e0ebb994e8e6" />

<img width="933" height="457" alt="healthtrack3" src="https://github.com/user-attachments/assets/8b9f8a3a-5260-4bac-ae66-e4dfd8608625" />



**Example output:**

| Condition | Confidence |
|---|---|
| Influenza | 81.7% |
| Gastroenteritis | 5.2% |
| Urinary Tract Infection | 4.9% |

Error cases:
- Empty submit -> `Please enter at least one symptom`
- No recognised symptoms, or a model failure -> `Unable to predict conditions at this time`
- Some unrecognised symptoms -> a warning, and the recognised ones are still used

## Project structure

```
app/
  __init__.py         create_app() factory; loads the model once at startup
  routes.py           HTTP only: parse -> service -> render (no ML logic)
  services/
    symptoms.py       parsing + validation (ValidationError)
    predictor.py      model wrapper, top-N + confidence (PredictionError)
  storage.py          SQLite save/list, parameterised SQL
  templates/, static/
ml/
  generate_dataset.py seeded mock dataset generator
  train.py            multi-hot encoding + LogisticRegression
  evaluate.py         accuracy, top-3 accuracy, per-class report
tests/                pytest suite (26 tests)
```

## Model: training and evaluation

- **Data:** `ml/generate_dataset.py` defines 10 conditions, each with a typical symptom profile (about 5-7 of 35 symptoms). Each row keeps every profile symptom with probability 0.75 and adds 0-2 random noise symptoms. 80 rows per condition, 800 total, seed 42 (reproducible). Profiles deliberately overlap (fever, fatigue, headache...) so confidences are not trivially 100%.
- **Features:** multi-hot vector over the symptom vocabulary (`MultiLabelBinarizer`).
- **Model:** multinomial `LogisticRegression`; `predict_proba` gives the confidence scores.
- **Split:** 80/20 stratified. The saved model is trained on the train split only, so the metrics are on truly held-out rows.
- **Results (160 test rows):** accuracy **0.969**, top-3 accuracy **0.994**.

**Caveat:** these metrics are on synthetic data generated from the same profiles the model learns, so they are optimistic and not clinically meaningful. The goal is a working, explainable pipeline.

## Key decisions

- **Flask + server-rendered templates:** no frontend build, small surface to explain.
- **Logistic regression over Naive Bayes:** simple and fast, and its probabilities are less overconfident than Naive Bayes on correlated features (symptoms overlap between conditions).
- **Typed exceptions** (`ValidationError`, `PredictionError`): services raise, routes translate to messages and HTTP codes (400 invalid input, 422 cannot predict). Unexpected model errors are logged and shown as the safe "Unable to predict" message.
- **App factory + model loaded once:** if the model file is missing the app still starts and shows the graceful error.
- **Save re-runs the prediction server-side** instead of trusting posted results.
- **Security:** parameterised SQL, Jinja autoescaping, length/count limits on input, session-based CSRF token on POST forms, `SECRET_KEY` from the environment, no secrets committed.
- **SQLite:** in the standard library; enough for "save results" with no auth.

## Limitations / next steps

Real clinical data and validation, probability calibration, free-text symptom matching (synonyms), severity/duration features, and user accounts for saved history.

## AI usage



- **Tools:** Claude (Anthropic) via claude.ai.
- **What it touched:** Used Claude as an assistant for code cleaning, improving code readability, suggesting refactoring approaches, and improving code organization and documentation.
- **What I verified / changed:** Designed and implemented the project independently, including the core functionality, logic, and other project components. Reviewed and incorporated relevant suggestions from Claude, made the necessary modifications, and ensured I understood the implementation and could explain the code and design decisions.
