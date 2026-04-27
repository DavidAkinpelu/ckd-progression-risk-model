"""Scheduled monitoring workflow for the CKD risk service."""
import argparse
import json
from pathlib import Path
from typing import Any

from ckd.monitor import DEFAULT_MONITOR_DIR, monitor_predictions

DEFAULT_STATUS_PATH = "artifacts/monitoring/status.json"
DEFAULT_ALERTS_PATH = "artifacts/monitoring/alerts.md"


def _build_alerts(summary: dict[str, Any]) -> list[str]:
    alerts = []
    drifted = summary.get("drifted_feature_count", 0)
    if drifted:
        alerts.append(
            f"{drifted} feature(s) exceeded the current drift thresholds: "
            + ", ".join(summary.get("drifted_features", []))
        )

    score_drift = summary.get("score_drift") or {}
    if score_drift.get("drift_detected"):
        alerts.append(
            "Prediction score drift detected "
            f"(ks_pvalue={score_drift.get('ks_pvalue'):.4f}, "
            f"mean_delta={score_drift.get('mean_delta'):.4f})."
        )

    latency = summary.get("latency") or {}
    p95_ms = latency.get("p95_ms")
    if p95_ms is not None and p95_ms > 100:
        alerts.append(f"P95 latency is {p95_ms:.2f}ms, above the 100ms target.")

    evidently_status = summary.get("evidently_status")
    if evidently_status not in {None, "ok"}:
        alerts.append(f"Evidently report generation status: {evidently_status}.")

    if not alerts:
        alerts.append("No drift or latency alerts triggered.")
    return alerts


def run_monitoring_workflow(
    reference_dir: str,
    audit_log: str,
    out_dir: str = DEFAULT_MONITOR_DIR,
    recent_limit: int = 500,
    reference_predictions: str = "artifacts/test_predictions.parquet",
    status_path: str = DEFAULT_STATUS_PATH,
    alerts_path: str = DEFAULT_ALERTS_PATH,
) -> dict[str, Any]:
    summary = monitor_predictions(
        reference_dir=reference_dir,
        audit_log=audit_log,
        out_dir=out_dir,
        recent_limit=recent_limit,
        reference_predictions=reference_predictions,
    )
    alerts = _build_alerts(summary)

    status = {
        "status": "alert" if alerts != ["No drift or latency alerts triggered."] else "ok",
        "summary": summary,
        "alerts": alerts,
    }

    status_file = Path(status_path)
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(json.dumps(status, indent=2))

    alerts_file = Path(alerts_path)
    alerts_file.parent.mkdir(parents=True, exist_ok=True)
    alerts_file.write_text("\n".join(f"- {line}" for line in alerts) + "\n")
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", default="artifacts/model")
    parser.add_argument("--audit-log", default="data/audit/audit.jsonl")
    parser.add_argument("--out-dir", default=DEFAULT_MONITOR_DIR)
    parser.add_argument("--recent-limit", type=int, default=500)
    parser.add_argument("--reference-predictions", default="artifacts/test_predictions.parquet")
    parser.add_argument("--status-path", default=DEFAULT_STATUS_PATH)
    parser.add_argument("--alerts-path", default=DEFAULT_ALERTS_PATH)
    args = parser.parse_args()

    status = run_monitoring_workflow(
        reference_dir=args.reference_dir,
        audit_log=args.audit_log,
        out_dir=args.out_dir,
        recent_limit=args.recent_limit,
        reference_predictions=args.reference_predictions,
        status_path=args.status_path,
        alerts_path=args.alerts_path,
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
