import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier


def _write_model_artifacts(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    feature_names = ["age", "sex_male", "lab_egfr"]

    X = pd.DataFrame(
        {
            "age": np.linspace(40, 80, 40),
            "sex_male": ([0, 1] * 20),
            "lab_egfr": np.linspace(60, 20, 40),
        }
    )
    y = np.array([0] * 20 + [1] * 20)
    model = HistGradientBoostingClassifier(random_state=42).fit(X, y)

    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "feature_names.json").write_text(json.dumps(feature_names))

    training_reference = X.copy()
    training_reference.insert(0, "id", np.arange(len(X)))
    training_reference["y_true"] = y
    training_reference.to_parquet(model_dir / "training_reference.parquet", index=False)


def _load_app(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "model"
    audit_log = tmp_path / "audit.jsonl"
    _write_model_artifacts(model_dir)

    monkeypatch.setenv("CKD_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("CKD_API_TOKEN", "secret-token")
    monkeypatch.setenv("CKD_MODEL_VERSION", "test-v1")
    monkeypatch.setenv("CKD_AUDIT_LOG", str(audit_log))
    monkeypatch.setenv("CKD_ENABLE_PRESIDIO", "0")

    import ckd.serve as serve

    serve = importlib.reload(serve)
    return serve, TestClient(serve.app), audit_log


def test_healthz_reports_model_source(monkeypatch, tmp_path: Path) -> None:
    serve, client, _ = _load_app(monkeypatch, tmp_path)

    response = client.get("/healthz")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_version"] == "test-v1"
    assert payload["model_source"].endswith("model.joblib")
    assert payload["model_source"] == str(Path(serve.MODEL_DIR) / "model.joblib")


def test_predict_json_requires_bearer_token(monkeypatch, tmp_path: Path) -> None:
    _, client, _ = _load_app(monkeypatch, tmp_path)

    response = client.post("/predict", json={"age": 66, "sex_male": 1, "lab_egfr": 32})

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid bearer token"


def test_predict_json_returns_prediction_and_audit_record(monkeypatch, tmp_path: Path) -> None:
    _, client, audit_log = _load_app(monkeypatch, tmp_path)

    response = client.post(
        "/predict",
        headers={"Authorization": "Bearer secret-token"},
        json={"age": 66, "sex_male": 1, "lab_egfr": 32, "notes": "Patient Jane Doe"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["risk_category"] in {"Low", "Moderate", "High"}
    assert payload["model_version"] == "test-v1"
    assert len(payload["top_factors"]) >= 1

    records = [json.loads(line) for line in audit_log.read_text().splitlines() if line.strip()]
    assert len(records) == 1
    record = records[0]
    assert record["user_id"].startswith("token:")
    assert record["model_version"] == "test-v1"
    assert "notes" not in record["payload"]
    assert record["payload"]["age"] == 66.0
    assert record["payload"]["lab_egfr"] == 32.0


def test_predict_form_validates_token_and_renders_result(monkeypatch, tmp_path: Path) -> None:
    _, client, audit_log = _load_app(monkeypatch, tmp_path)

    unauthorized = client.post(
        "/",
        data={"api_token": "wrong", "age": "66", "sex": "M", "race": "white", "lab_egfr": "32"},
    )
    assert unauthorized.status_code == 401
    assert "invalid clinician token" in unauthorized.text

    authorized = client.post(
        "/",
        data={
            "api_token": "secret-token",
            "age": "66",
            "sex": "M",
            "race": "white",
            "lab_egfr": "32",
            "notes": "Patient John Smith",
        },
    )

    assert authorized.status_code == 200
    assert "risk-card" in authorized.text
    assert "Top contributing factors" in authorized.text

    records = [json.loads(line) for line in audit_log.read_text().splitlines() if line.strip()]
    assert len(records) == 1
    assert records[0]["payload"]["sex_male"] == 1
    assert records[0]["payload"]["race_white"] == 1
    assert "notes" not in records[0]["payload"]
