from app import create_app


def test_index_renders_form(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Check conditions" in r.data


def test_empty_submit_shows_error(client):
    r = client.post("/predict", data={"symptoms": ""})
    assert r.status_code == 400
    assert b"Please enter at least one symptom" in r.data


def test_valid_submit_shows_three_conditions(client):
    r = client.post("/predict", data={"symptoms": "fever, cough, headache"})
    assert r.status_code == 200
    assert r.data.count(b'<div class="bar">') == 3
    assert b"%" in r.data


def test_unknown_symptoms_warning_when_some_known(client):
    r = client.post("/predict", data={"symptoms": "fever, asdfgh"})
    assert r.status_code == 200 and b"recognise" in r.data


def test_gibberish_shows_unable_to_predict(client):
    r = client.post("/predict", data={"symptoms": "asdfgh"})
    assert r.status_code == 422
    assert b"Unable to predict conditions at this time" in r.data


def test_model_exception_handled_gracefully(client, app):
    class Broken:
        vocab = ["fever"]

        def predict(self, *a, **k):
            raise RuntimeError("boom")

    app.extensions["predictor"] = Broken()
    r = client.post("/predict", data={"symptoms": "fever"})
    assert r.status_code == 422
    assert b"Unable to predict conditions at this time" in r.data


def test_missing_model_file_app_still_starts(tmp_path):
    app = create_app({"TESTING": True, "MODEL_PATH": str(tmp_path / "nope.joblib"),
                      "DATABASE": str(tmp_path / "t.db"), "CSRF_ENABLED": False})
    r = app.test_client().post("/predict", data={"symptoms": "fever"})
    assert b"Unable to predict conditions at this time" in r.data


def test_save_then_list(client):
    assert b"Nothing saved yet" in client.get("/saved").data
    r = client.post("/save", data={"symptoms": "fever, cough"})
    assert r.status_code == 200 and b"Results saved" in r.data
    page = client.get("/saved").data
    assert b"fever" in page and b"%" in page


def test_xss_is_escaped(client):
    r = client.post("/predict", data={"symptoms": "<script>alert(1)</script>"})
    assert b"<script>alert(1)</script>" not in r.data


def test_csrf_enforced_when_enabled(model_path, tmp_path):
    app = create_app({"TESTING": True, "MODEL_PATH": str(model_path),
                      "DATABASE": str(tmp_path / "c.db"), "CSRF_ENABLED": True, "SECRET_KEY": "x"})
    c = app.test_client()
    assert c.post("/predict", data={"symptoms": "fever"}).status_code == 400
    c.get("/")
    with c.session_transaction() as s:
        token = s["csrf"]
    assert c.post("/predict", data={"symptoms": "fever", "csrf_token": token}).status_code == 200