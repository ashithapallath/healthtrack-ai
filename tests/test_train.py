import json

import joblib

from ml import evaluate, generate_dataset, train


def test_pipeline_produces_loadable_model_and_metrics(tmp_path):
    csv_path = tmp_path / "d.csv"
    generate_dataset.generate(csv_path, rows_per_condition=20)
    model_path = train.train(csv_path, tmp_path / "m.joblib")
    bundle = joblib.load(model_path)
    assert {"model", "vocab"} <= bundle.keys() and len(bundle["vocab"]) > 10

    metrics = evaluate.evaluate(csv_path, model_path, tmp_path / "metrics.json")
    assert 0 <= metrics["accuracy"] <= metrics["top3_accuracy"] <= 1
    assert json.loads((tmp_path / "metrics.json").read_text())["n_test"] > 0


def test_dataset_is_reproducible(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    generate_dataset.generate(a, 10, seed=1)
    generate_dataset.generate(b, 10, seed=1)
    assert a.read_text() == b.read_text()
