import pytest

from app import create_app
from ml import generate_dataset, train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    """Train a small model on a freshly generated dataset; no dependence on real artifacts."""
    d = tmp_path_factory.mktemp("model")
    csv_path = d / "symptoms.csv"
    generate_dataset.generate(csv_path, rows_per_condition=30)
    return train.train(csv_path, d / "model.joblib")


@pytest.fixture
def app(model_path, tmp_path):
    return create_app({
        "TESTING": True,
        "MODEL_PATH": str(model_path),
        "DATABASE": str(tmp_path / "test.db"),
        "CSRF_ENABLED": False,
        "SECRET_KEY": "test",
    })


@pytest.fixture
def client(app):
    return app.test_client()
