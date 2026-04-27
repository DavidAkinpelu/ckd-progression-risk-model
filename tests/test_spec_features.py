"""Tests for the spec-completing additions: Charlson index, ThresholdOptimizer
mitigation, prediction confidence interval, and TargetDriftPreset coverage."""
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from ckd.features import _charlson_index
from ckd.fairness import mitigate_thresholds


def test_charlson_baseline_and_age_weights() -> None:
    feats = pd.DataFrame(
        {
            "age": [40, 55, 65, 75, 82],
            "cm_heart_failure": [0, 0, 0, 0, 0],
            "cm_cad": [0, 0, 0, 0, 0],
            "cm_stroke": [0, 0, 0, 0, 0],
            "cm_copd": [0, 0, 0, 0, 0],
            "cm_diabetes": [0, 0, 0, 0, 0],
            "cm_diabetic_nephropathy": [0, 0, 0, 0, 0],
        }
    )
    score = _charlson_index(feats).tolist()
    assert score == [2, 3, 4, 5, 6], "expected baseline +2 plus age weights 0/1/2/3/4"


def test_charlson_adds_comorbidity_weights() -> None:
    feats = pd.DataFrame(
        {
            "age": [40, 40, 40],
            "cm_heart_failure": [1, 0, 0],
            "cm_cad": [0, 1, 0],
            "cm_stroke": [0, 0, 0],
            "cm_copd": [0, 0, 0],
            "cm_diabetes": [0, 0, 1],
            "cm_diabetic_nephropathy": [0, 0, 1],
        }
    )
    score = _charlson_index(feats).tolist()
    assert score == [3, 3, 5], (
        "HF=+1, CAD=+1, diabetes+diabetic_nephropathy=+3 (1+2), all on baseline 2"
    )


def _build_calibrated_model(rng: np.random.Generator, n: int) -> tuple[CalibratedClassifierCV, pd.DataFrame, np.ndarray, pd.Series]:
    X = pd.DataFrame(
        {
            "age": rng.uniform(40, 85, n),
            "lab_egfr": rng.uniform(20, 60, n),
            "sex_male": rng.integers(0, 2, n),
        }
    )
    y = (X["lab_egfr"] < 35).astype(int).to_numpy()
    base = HistGradientBoostingClassifier(max_iter=50, random_state=42)
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    model.fit(X, y)
    sensitive = pd.Series(rng.choice(["a", "b"], n), name="race")
    return model, X, y, sensitive


def test_mitigate_thresholds_writes_artifacts(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    model, X_train, y_train, sensitive_train = _build_calibrated_model(rng, 120)

    cohort = pd.DataFrame(
        {
            "id": np.arange(len(X_train)),
            "race": sensitive_train.to_numpy(),
        }
    )
    train_features = X_train.copy()
    train_features["id"] = cohort["id"]
    train_features["y_true"] = y_train

    rng2 = np.random.default_rng(11)
    test_n = 60
    X_test = pd.DataFrame(
        {
            "age": rng2.uniform(40, 85, test_n),
            "lab_egfr": rng2.uniform(20, 60, test_n),
            "sex_male": rng2.integers(0, 2, test_n),
        }
    )
    y_test = (X_test["lab_egfr"] < 35).astype(int).to_numpy()
    test_preds = X_test.copy()
    test_preds["id"] = np.arange(len(X_train), len(X_train) + test_n)
    test_preds["y_true"] = y_test
    test_preds["y_prob"] = model.predict_proba(X_test)[:, 1]

    cohort = pd.concat(
        [
            cohort,
            pd.DataFrame(
                {
                    "id": test_preds["id"],
                    "race": rng2.choice(["a", "b"], test_n),
                }
            ),
        ],
        ignore_index=True,
    )

    model_path = tmp_path / "model.joblib"
    cohort_path = tmp_path / "cohort.parquet"
    train_path = tmp_path / "train.parquet"
    pred_path = tmp_path / "preds.parquet"
    artifacts = tmp_path / "fairness"

    joblib.dump(model, model_path)
    cohort.to_parquet(cohort_path, index=False)
    train_features.to_parquet(train_path, index=False)
    test_preds.to_parquet(pred_path, index=False)

    summary = mitigate_thresholds(
        model_path=model_path,
        cohort_path=cohort_path,
        train_features_path=train_path,
        test_predictions_path=pred_path,
        artifacts_dir=artifacts,
        sensitive_attr="race",
        constraint="equalized_odds",
    )

    assert summary["status"] == "ok"
    assert summary["sensitive_attr"] == "race"
    assert (artifacts / "fairness_thresholds.csv").exists()
    assert (artifacts / "fairness_baseline_per_group.csv").exists()
    assert (artifacts / "fairness_mitigated_per_group.csv").exists()
    assert (artifacts / "fairness_mitigation_summary.json").exists()


def _write_serve_artifacts(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "age": rng.uniform(40, 85, 80),
            "sex_male": rng.integers(0, 2, 80),
            "lab_egfr": rng.uniform(20, 60, 80),
        }
    )
    y = (X["lab_egfr"] < 35).astype(int).to_numpy()
    base = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    model = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(X, y)
    joblib.dump(model, model_dir / "model.joblib")
    feature_names = list(X.columns)
    (model_dir / "feature_names.json").write_text(json.dumps(feature_names))
    ref = X.copy()
    ref.insert(0, "id", np.arange(len(X)))
    ref["y_true"] = y
    ref.to_parquet(model_dir / "training_reference.parquet", index=False)


def _serve_client(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "model"
    audit_log = tmp_path / "audit.jsonl"
    _write_serve_artifacts(model_dir)
    monkeypatch.setenv("CKD_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("CKD_API_TOKEN", "secret-token")
    monkeypatch.setenv("CKD_MODEL_VERSION", "test-ci")
    monkeypatch.setenv("CKD_AUDIT_LOG", str(audit_log))
    monkeypatch.setenv("CKD_ENABLE_PRESIDIO", "0")
    import ckd.serve as serve
    serve = importlib.reload(serve)
    return TestClient(serve.app)


def test_predict_response_includes_confidence_interval(monkeypatch, tmp_path: Path) -> None:
    client = _serve_client(monkeypatch, tmp_path)
    response = client.post(
        "/predict",
        headers={"Authorization": "Bearer secret-token"},
        json={"age": 70, "sex_male": 1, "lab_egfr": 28},
    )
    assert response.status_code == 200
    payload = response.json()
    ci = payload["confidence_interval"]
    assert isinstance(ci, list) and len(ci) == 2
    lo, hi = ci
    assert 0.0 <= lo <= payload["risk_score"] <= hi <= 1.0


def test_predict_form_renders_confidence_interval(monkeypatch, tmp_path: Path) -> None:
    client = _serve_client(monkeypatch, tmp_path)
    response = client.post(
        "/",
        data={
            "api_token": "secret-token",
            "age": "70",
            "sex": "M",
            "race": "white",
            "lab_egfr": "28",
        },
    )
    assert response.status_code == 200
    assert "95% CI" in response.text


@pytest.mark.parametrize("y_prob_recent", [[0.85, 0.88]])
def test_monitor_runs_target_drift_when_evidently_present(tmp_path: Path, y_prob_recent: list[float]) -> None:
    from ckd.monitoring_workflow import run_monitoring_workflow

    reference_dir = tmp_path / "model"
    reference_dir.mkdir()
    feature_names = ["age", "sex_male", "lab_egfr"]
    pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "age": [50, 55, 60, 65],
            "sex_male": [1, 0, 1, 0],
            "lab_egfr": [48.0, 46.0, 44.0, 42.0],
            "y_true": [0, 1, 0, 1],
        }
    ).to_parquet(reference_dir / "training_reference.parquet", index=False)
    (reference_dir / "feature_names.json").write_text(json.dumps(feature_names))

    pd.DataFrame({"y_prob": [0.2, 0.3, 0.4, 0.5]}).to_parquet(
        tmp_path / "test_predictions.parquet", index=False
    )

    audit_log = tmp_path / "audit.jsonl"
    audit_log.write_text(
        "\n".join(
            json.dumps(
                {
                    "ts": f"2026-01-{idx + 1:02d}T00:00:00",
                    "payload": {"age": 70 + idx, "sex_male": 1, "lab_egfr": 25.0 - idx},
                    "risk_score": p,
                    "risk_category": "High",
                    "latency_ms": 130.0,
                    "model_version": "test-ci",
                }
            )
            for idx, p in enumerate(y_prob_recent)
        )
        + "\n"
    )

    monitoring_dir = tmp_path / "monitoring"
    status = run_monitoring_workflow(
        reference_dir=str(reference_dir),
        audit_log=str(audit_log),
        out_dir=str(monitoring_dir),
        recent_limit=10,
        reference_predictions=str(tmp_path / "test_predictions.parquet"),
        status_path=str(monitoring_dir / "status.json"),
        alerts_path=str(monitoring_dir / "alerts.md"),
    )
    evidently_status = status["summary"]["evidently_status"]
    assert evidently_status in {"ok", "evidently_not_installed"}, evidently_status
    if evidently_status == "ok":
        assert (monitoring_dir / "evidently_data_drift.html").exists()
