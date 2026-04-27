"""Daily CKD monitoring DAG."""
from datetime import datetime
import os

from airflow import DAG
from airflow.operators.python import PythonOperator


def _run_ckd_monitoring() -> None:
    from ckd.monitoring_workflow import run_monitoring_workflow

    run_monitoring_workflow(
        reference_dir=os.environ.get("CKD_MODEL_DIR", "artifacts/model"),
        audit_log=os.environ.get("CKD_AUDIT_LOG", "data/audit/audit.jsonl"),
        out_dir=os.environ.get("CKD_MONITOR_OUT_DIR", "artifacts/monitoring"),
        recent_limit=int(os.environ.get("CKD_MONITOR_RECENT_LIMIT", "500")),
        reference_predictions=os.environ.get(
            "CKD_REFERENCE_PREDICTIONS",
            "artifacts/test_predictions.parquet",
        ),
        status_path=os.environ.get("CKD_MONITOR_STATUS_PATH", "artifacts/monitoring/status.json"),
        alerts_path=os.environ.get("CKD_MONITOR_ALERTS_PATH", "artifacts/monitoring/alerts.md"),
    )


with DAG(
    dag_id="ckd_model_monitoring",
    schedule="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ckd", "monitoring"],
) as dag:
    run_monitoring = PythonOperator(
        task_id="run_ckd_monitoring",
        python_callable=_run_ckd_monitoring,
    )
