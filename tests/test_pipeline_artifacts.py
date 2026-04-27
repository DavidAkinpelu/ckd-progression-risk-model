from pathlib import Path
import json

import numpy as np
import pandas as pd

from ckd.eda import run_eda
from ckd.fairness import audit as run_fairness_audit
from ckd.monitoring_workflow import run_monitoring_workflow
from ckd.train import train


def _feature_frame(n_rows: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="D")
    progressed = np.array([idx % 2 for idx in range(n_rows)], dtype=int)
    return pd.DataFrame(
        {
            "id": np.arange(n_rows),
            "index_date": dates,
            "age": np.linspace(45, 80, n_rows),
            "gender": np.where(np.arange(n_rows) % 2 == 0, "M", "F"),
            "race": np.where(np.arange(n_rows) % 3 == 0, "white", "black"),
            "ethnicity": np.where(np.arange(n_rows) % 4 == 0, "hispanic", "nonhispanic"),
            "sex_male": (np.arange(n_rows) % 2 == 0).astype(int),
            "lab_egfr": np.linspace(55, 25, n_rows),
            "lab_creatinine": np.linspace(1.1, 2.3, n_rows),
            "lab_hba1c": np.where(np.arange(n_rows) % 5 == 0, np.nan, np.linspace(5.8, 8.2, n_rows)),
            "lab_sbp": np.linspace(120, 150, n_rows),
            "lab_bmi": np.linspace(24, 34, n_rows),
            "cm_diabetes": (np.arange(n_rows) % 3 == 0).astype(int),
            "med_acei_arb": (np.arange(n_rows) % 4 == 0).astype(int),
            "progressed": progressed,
        }
    )


def test_run_eda_writes_expected_artifacts(tmp_path: Path) -> None:
    features = _feature_frame()
    features_path = tmp_path / "features.parquet"
    artifacts_dir = tmp_path / "eda"
    features.to_parquet(features_path, index=False)

    summary = run_eda(str(features_path), str(artifacts_dir))

    assert summary["rows"] == len(features)
    assert (artifacts_dir / "dataset_summary.json").exists()
    assert (artifacts_dir / "missingness.csv").exists()
    assert (artifacts_dir / "subgroup_progression.csv").exists()
    assert (artifacts_dir / "correlation_matrix.csv").exists()
    assert (artifacts_dir / "temporal_availability.csv").exists()


def test_fairness_audit_writes_expected_artifacts(tmp_path: Path) -> None:
    features = _feature_frame()
    cohort = features[["id", "age", "gender", "race", "ethnicity"]].copy()
    cohort["insurance_type"] = np.where(cohort["id"] % 2 == 0, "insured", "self_pay_or_uninsured")
    preds = features[["id", "age", "sex_male", "lab_egfr"]].copy()
    preds["y_true"] = features["progressed"]
    preds["y_prob"] = np.linspace(0.1, 0.9, len(features))

    cohort_path = tmp_path / "cohort.parquet"
    preds_path = tmp_path / "preds.parquet"
    artifacts_dir = tmp_path / "fairness"
    cohort.to_parquet(cohort_path, index=False)
    preds.to_parquet(preds_path, index=False)

    result = run_fairness_audit(str(cohort_path), str(preds_path), str(artifacts_dir), threshold=0.5)

    assert not result["per_group"].empty
    assert (artifacts_dir / "fairness_per_group.csv").exists()
    assert (artifacts_dir / "fairness_gap_summary.csv").exists()
    assert (artifacts_dir / "fairness_equalized_odds.csv").exists()
    assert (artifacts_dir / "fairness_recommendations.md").exists()
    assert (artifacts_dir / "fairness_summary.json").exists()


def test_train_writes_temporal_validation_artifacts(tmp_path: Path, monkeypatch) -> None:
    features = _feature_frame()
    features_path = tmp_path / "features.parquet"
    artifacts_dir = tmp_path / "artifacts"
    tracking_dir = tmp_path / "mlruns"
    features.to_parquet(features_path, index=False)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file://{tracking_dir}")
    metrics = train(str(features_path), str(artifacts_dir), mlflow_experiment="ckd-test")

    assert metrics["split_strategy"] == "temporal"
    assert (artifacts_dir / "metrics.json").exists()
    assert (artifacts_dir / "split_summary.json").exists()
    assert (artifacts_dir / "decision_curve.csv").exists()
    assert (artifacts_dir / "temporal_cv_metrics.csv").exists()
    assert (artifacts_dir / "val_predictions.parquet").exists()
    assert (artifacts_dir / "test_predictions.parquet").exists()
    assert (artifacts_dir / "model" / "training_reference.parquet").exists()


def test_monitoring_workflow_writes_status_and_alerts(tmp_path: Path) -> None:
    reference_dir = tmp_path / "model"
    monitoring_dir = tmp_path / "monitoring"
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
    records = [
        {
            "ts": "2026-01-01T00:00:00",
            "payload": {"age": 75, "sex_male": 1, "lab_egfr": 25.0},
            "risk_score": 0.85,
            "risk_category": "High",
            "latency_ms": 140.0,
            "model_version": "synthea-v0.1",
        },
        {
            "ts": "2026-01-02T00:00:00",
            "payload": {"age": 78, "sex_male": 1, "lab_egfr": 22.0},
            "risk_score": 0.88,
            "risk_category": "High",
            "latency_ms": 135.0,
            "model_version": "synthea-v0.1",
        },
    ]
    audit_log.write_text("".join(json.dumps(row) + "\n" for row in records))

    status = run_monitoring_workflow(
        reference_dir=str(reference_dir),
        audit_log=str(audit_log),
        out_dir=str(monitoring_dir),
        recent_limit=10,
        reference_predictions=str(tmp_path / "test_predictions.parquet"),
        status_path=str(monitoring_dir / "status.json"),
        alerts_path=str(monitoring_dir / "alerts.md"),
    )

    assert status["status"] == "alert"
    assert (monitoring_dir / "status.json").exists()
    assert (monitoring_dir / "alerts.md").exists()
    assert (monitoring_dir / "feature_drift.csv").exists()
