"""Prediction drift monitoring for the CKD risk service."""
import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ckd.audit import AUDIT_PATH_ENV, DEFAULT_AUDIT_PATH

try:
    from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.legacy.pipeline.column_mapping import ColumnMapping
    from evidently.legacy.report import Report
except ImportError:
    try:
        from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report
    except ImportError:
        DataDriftPreset = None
        TargetDriftPreset = None
        ColumnMapping = None
        Report = None

REFERENCE_DIR_ENV = "CKD_MODEL_DIR"
DEFAULT_REFERENCE_DIR = "artifacts/model"
DEFAULT_MONITOR_DIR = "artifacts/monitoring"
DEFAULT_REFERENCE_PREDICTIONS = "artifacts/test_predictions.parquet"

EXCLUDE_REFERENCE_COLUMNS = {"id", "y_true", "y_prob"}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _reference_dir() -> Path:
    return Path(os.environ.get(REFERENCE_DIR_ENV, DEFAULT_REFERENCE_DIR))


def _audit_path() -> Path:
    return Path(os.environ.get(AUDIT_PATH_ENV, DEFAULT_AUDIT_PATH))


def _load_feature_names(reference_dir: Path) -> list[str]:
    feature_names_path = reference_dir / "feature_names.json"
    if feature_names_path.exists():
        return json.loads(feature_names_path.read_text())
    reference = pd.read_parquet(reference_dir / "training_reference.parquet")
    return [column for column in reference.columns if column not in EXCLUDE_REFERENCE_COLUMNS]


def _load_reference_frame(reference_dir: Path, feature_names: list[str]) -> pd.DataFrame:
    reference = pd.read_parquet(reference_dir / "training_reference.parquet")
    return reference.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce")


def _load_recent_frame(audit_path: Path, feature_names: list[str], limit: int | None) -> pd.DataFrame:
    records = _load_jsonl(audit_path)
    rows = []
    for record in records:
        payload = record.get("payload")
        if not isinstance(payload, dict):
            continue
        row = {name: payload.get(name, np.nan) for name in feature_names}
        row["risk_score"] = record.get("risk_score")
        row["risk_category"] = record.get("risk_category")
        row["latency_ms"] = record.get("latency_ms")
        row["model_version"] = record.get("model_version")
        row["ts"] = record.get("ts")
        rows.append(row)

    if limit is not None:
        rows = rows[-limit:]

    recent = pd.DataFrame(rows)
    if recent.empty:
        return recent

    for name in feature_names + ["risk_score", "latency_ms"]:
        if name in recent.columns:
            recent[name] = pd.to_numeric(recent[name], errors="coerce")
    recent["ts"] = pd.to_datetime(recent["ts"], errors="coerce", utc=True)
    return recent


def _is_binary(series: pd.Series) -> bool:
    values = set(series.dropna().unique().tolist())
    return bool(values) and values.issubset({0, 1})


def _numeric_drift(reference: pd.Series, recent: pd.Series) -> dict[str, Any]:
    reference_clean = reference.dropna()
    recent_clean = recent.dropna()
    if recent_clean.empty:
        return {
            "kind": "numeric",
            "recent_non_null": 0,
            "drift_detected": True,
            "reason": "no recent values",
        }

    ks_stat = None
    ks_pvalue = None
    if not reference_clean.empty and len(reference_clean) > 1 and len(recent_clean) > 1:
        ks_result = ks_2samp(reference_clean, recent_clean)
        ks_stat = float(ks_result.statistic)
        ks_pvalue = float(ks_result.pvalue)

    missing_delta = float(recent.isna().mean() - reference.isna().mean())
    mean_delta = float(recent_clean.mean() - reference_clean.mean()) if not reference_clean.empty else np.nan
    drift_detected = bool(
        abs(missing_delta) >= 0.10 or (ks_pvalue is not None and ks_pvalue < 0.05)
    )
    return {
        "kind": "numeric",
        "reference_mean": float(reference_clean.mean()) if not reference_clean.empty else np.nan,
        "recent_mean": float(recent_clean.mean()),
        "mean_delta": mean_delta,
        "reference_missing_rate": float(reference.isna().mean()),
        "recent_missing_rate": float(recent.isna().mean()),
        "missing_rate_delta": missing_delta,
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_pvalue,
        "recent_non_null": int(recent_clean.shape[0]),
        "drift_detected": drift_detected,
    }


def _binary_drift(reference: pd.Series, recent: pd.Series) -> dict[str, Any]:
    reference_clean = reference.dropna()
    recent_clean = recent.dropna()
    if recent_clean.empty:
        return {
            "kind": "binary",
            "recent_non_null": 0,
            "drift_detected": True,
            "reason": "no recent values",
        }

    ref_rate = float(reference_clean.mean()) if not reference_clean.empty else np.nan
    recent_rate = float(recent_clean.mean())
    rate_delta = float(recent_rate - ref_rate) if not np.isnan(ref_rate) else np.nan
    drift_detected = bool(abs(rate_delta) >= 0.10) if not np.isnan(rate_delta) else False
    return {
        "kind": "binary",
        "reference_rate": ref_rate,
        "recent_rate": recent_rate,
        "rate_delta": rate_delta,
        "reference_missing_rate": float(reference.isna().mean()),
        "recent_missing_rate": float(recent.isna().mean()),
        "recent_non_null": int(recent_clean.shape[0]),
        "drift_detected": drift_detected,
    }


def _feature_drift(reference: pd.DataFrame, recent: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for name in feature_names:
        ref_col = pd.to_numeric(reference[name], errors="coerce")
        recent_col = pd.to_numeric(recent[name], errors="coerce")
        metrics = _binary_drift(ref_col, recent_col) if _is_binary(ref_col) else _numeric_drift(ref_col, recent_col)
        rows.append({"feature": name, **metrics})
    return pd.DataFrame(rows).sort_values(["drift_detected", "feature"], ascending=[False, True])


def _score_drift(reference_predictions_path: Path, recent: pd.DataFrame) -> dict[str, Any] | None:
    if "risk_score" not in recent.columns or recent["risk_score"].dropna().empty:
        return None
    if not reference_predictions_path.exists():
        return None

    reference_predictions = pd.read_parquet(reference_predictions_path)
    if "y_prob" not in reference_predictions.columns:
        return None

    reference_scores = pd.to_numeric(reference_predictions["y_prob"], errors="coerce").dropna()
    recent_scores = pd.to_numeric(recent["risk_score"], errors="coerce").dropna()
    if reference_scores.empty or recent_scores.empty:
        return None

    ks_result = ks_2samp(reference_scores, recent_scores)
    return {
        "reference_mean": float(reference_scores.mean()),
        "recent_mean": float(recent_scores.mean()),
        "mean_delta": float(recent_scores.mean() - reference_scores.mean()),
        "ks_statistic": float(ks_result.statistic),
        "ks_pvalue": float(ks_result.pvalue),
        "drift_detected": bool(ks_result.pvalue < 0.05),
        "recent_count": int(recent_scores.shape[0]),
    }


def _latency_summary(recent: pd.DataFrame) -> dict[str, Any] | None:
    if "latency_ms" not in recent.columns:
        return None
    latencies = pd.to_numeric(recent["latency_ms"], errors="coerce").dropna()
    if latencies.empty:
        return None
    return {
        "count": int(latencies.shape[0]),
        "p50_ms": float(latencies.quantile(0.50)),
        "p95_ms": float(latencies.quantile(0.95)),
        "mean_ms": float(latencies.mean()),
    }


def _write_evidently_report(
    reference: pd.DataFrame,
    recent: pd.DataFrame,
    out_html: Path,
    reference_predictions: pd.Series | None = None,
    recent_predictions: pd.Series | None = None,
) -> str | None:
    if Report is None or DataDriftPreset is None:
        return "evidently_not_installed"

    metrics = [DataDriftPreset()]
    column_mapping = None
    empty_in_current = [
        col for col in recent.columns if recent[col].dropna().empty
    ]
    ref = reference.drop(columns=empty_in_current, errors="ignore").copy()
    cur = recent.drop(columns=empty_in_current, errors="ignore").copy()
    if (
        TargetDriftPreset is not None
        and ColumnMapping is not None
        and reference_predictions is not None
        and recent_predictions is not None
        and not reference_predictions.dropna().empty
        and not recent_predictions.dropna().empty
    ):
        ref["prediction"] = reference_predictions.to_numpy()
        cur["prediction"] = recent_predictions.to_numpy()
        column_mapping = ColumnMapping(prediction="prediction")
        metrics.append(TargetDriftPreset())

    try:
        report = Report(metrics=metrics)
        report.run(reference_data=ref, current_data=cur, column_mapping=column_mapping)
        report.save_html(str(out_html))
    except Exception as exc:
        return f"evidently_failed: {exc}"
    return None


def monitor_predictions(
    reference_dir: str | Path,
    audit_log: str | Path,
    out_dir: str | Path,
    recent_limit: int = 500,
    reference_predictions: str | Path = DEFAULT_REFERENCE_PREDICTIONS,
) -> dict[str, Any]:
    reference_dir = Path(reference_dir)
    audit_log = Path(audit_log)
    out_dir = Path(out_dir)

    feature_names = _load_feature_names(reference_dir)
    reference = _load_reference_frame(reference_dir, feature_names)
    recent = _load_recent_frame(audit_log, feature_names, recent_limit)
    if recent.empty:
        raise ValueError(
            "No structured payloads found in the audit log. Generate fresh predictions after this monitoring update."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    feature_drift = _feature_drift(reference, recent, feature_names)
    feature_drift.to_csv(out_dir / "feature_drift.csv", index=False)

    score_drift = _score_drift(Path(reference_predictions), recent)
    latency = _latency_summary(recent)

    recent_features = recent.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce")
    reference_predictions_path = Path(reference_predictions)
    reference_score_series: pd.Series | None = None
    if reference_predictions_path.exists():
        ref_preds = pd.read_parquet(reference_predictions_path)
        if "y_prob" in ref_preds.columns:
            reference_score_series = pd.to_numeric(ref_preds["y_prob"], errors="coerce")
    recent_score_series = pd.to_numeric(recent.get("risk_score"), errors="coerce") if "risk_score" in recent.columns else None

    if reference_score_series is not None and recent_score_series is not None:
        ref_n = min(len(reference), len(reference_score_series))
        rec_n = min(len(recent_features), len(recent_score_series))
        reference_aligned = reference.iloc[:ref_n].reset_index(drop=True)
        recent_features_aligned = recent_features.iloc[:rec_n].reset_index(drop=True)
        ref_pred_aligned = reference_score_series.iloc[:ref_n].reset_index(drop=True)
        rec_pred_aligned = recent_score_series.iloc[:rec_n].reset_index(drop=True)
    else:
        reference_aligned = reference
        recent_features_aligned = recent_features
        ref_pred_aligned = None
        rec_pred_aligned = None

    evidently_error = _write_evidently_report(
        reference_aligned,
        recent_features_aligned,
        out_dir / "evidently_data_drift.html",
        reference_predictions=ref_pred_aligned,
        recent_predictions=rec_pred_aligned,
    )

    summary = {
        "reference_rows": int(reference.shape[0]),
        "recent_rows": int(recent.shape[0]),
        "recent_window_limit": int(recent_limit),
        "recent_time_min": None if recent["ts"].isna().all() else recent["ts"].min().isoformat(),
        "recent_time_max": None if recent["ts"].isna().all() else recent["ts"].max().isoformat(),
        "drifted_feature_count": int(feature_drift["drift_detected"].fillna(False).sum()),
        "drifted_features": feature_drift.loc[feature_drift["drift_detected"], "feature"].tolist(),
        "score_drift": score_drift,
        "latency": latency,
        "evidently_status": "ok" if evidently_error is None else evidently_error,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    recent.to_parquet(out_dir / "recent_predictions.parquet", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", default=str(_reference_dir()))
    parser.add_argument("--audit-log", default=str(_audit_path()))
    parser.add_argument("--out-dir", default=DEFAULT_MONITOR_DIR)
    parser.add_argument("--recent-limit", type=int, default=500)
    parser.add_argument("--reference-predictions", default=DEFAULT_REFERENCE_PREDICTIONS)
    args = parser.parse_args()

    summary = monitor_predictions(
        reference_dir=args.reference_dir,
        audit_log=args.audit_log,
        out_dir=args.out_dir,
        recent_limit=args.recent_limit,
        reference_predictions=args.reference_predictions,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
