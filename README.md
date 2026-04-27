# CKD Progression Risk Model

End-to-end ML pipeline predicting progression from Stage 3 CKD to Stage 4/5 within 12 months.

## Status
Track A (Synthea synthetic data) — in progress. Track B (CRIC real cohort) — application pending.

The original spec lists MIMIC-IV (preferred) and the UCI CKD dataset (fallback).
This repo runs on Synthea synthetic EHR exports because both spec-listed
sources require off-repo enrolment: MIMIC-IV is gated behind PhysioNet
credentialing (~1 week + CITI training) and UCI CKD is cross-sectional, too
small to support temporal validation. Synthea reproduces the same coding
conventions (SNOMED / LOINC / RxNorm) and supports longitudinal cohort
construction, so the model code is portable to MIMIC-IV without changes once
credentialing completes.

## Layout
- `src/ckd/` — Python package: cohort, features, train, eval, fairness, serve
- `data/` — gitignored: raw Synthea output, processed cohorts
- `notebooks/` — exploratory EDA
- `artifacts/` — model artifacts, figures, SHAP plots
- `tests/` — pytest

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[fairness,serve,monitor,dev]"

make synthea          # generate a synthetic cohort sample under synthea/output_smoke

python -m ckd.cohort \
  --synthea-csv synthea/output_smoke/csv \
  --out data/processed/cohort.parquet

python -m ckd.features \
  --synthea-csv synthea/output_smoke/csv \
  --cohort data/processed/cohort.parquet \
  --out data/processed/features.parquet

ckd-eda --features data/processed/features.parquet --artifacts artifacts/eda
python -m ckd.train --features data/processed/features.parquet --artifacts artifacts
python -m ckd.explain --features data/processed/features.parquet --artifacts artifacts
python -m ckd.fairness \
  --cohort data/processed/cohort.parquet \
  --predictions artifacts/test_predictions.parquet \
  --artifacts artifacts/fairness
```

Training uses chronological `index_date` splits and writes temporal validation
artifacts, including `split_summary.json`, `val_predictions.parquet`,
`temporal_cv_metrics.csv`, and `decision_curve.csv`.

The detailed step-by-step runbook (with explanations of what each stage does
and what artifacts it writes) lives in [`docs/junior_engineer_guide.md`](docs/junior_engineer_guide.md).

## EDA
The repo now includes a reproducible EDA CLI:

```bash
ckd-eda --features path/to/features.parquet
```

It writes:

- `artifacts/eda/dataset_summary.json`
- `artifacts/eda/missingness.csv`
- `artifacts/eda/subgroup_progression.csv`
- `artifacts/eda/correlation_matrix.csv`
- `artifacts/eda/target_correlations.csv`
- `artifacts/eda/temporal_availability.csv`

## Serve
The app now ships as a single FastAPI service:

- `GET /` renders the clinician form
- `POST /` returns the HTMX result fragment
- `POST /predict` serves the authenticated JSON API

The service expects model artifacts in `artifacts/model` by default, or from
`CKD_MODEL_DIR` if you override it. If you want registry-backed serving for the
prediction model itself, set `CKD_MODEL_URI` to an MLflow model URI and keep
`CKD_MODEL_DIR` pointed at the companion feature/reference artifacts.

```bash
export CKD_API_TOKEN=dev-token
ckd-serve
# or: uvicorn ckd.serve:app --host 0.0.0.0 --port 8000
```

The HTML form requires the same token as the JSON API. For local development,
the default token is `dev-token` unless `CKD_API_TOKEN` is set.

Containerized local run:

```bash
cp .env.example .env
docker compose up --build ckd-service
```

For a Traefik-backed deployment behind Cloudflare Tunnel, use the included
`docker-compose.traefik.yml` override described in
`docs/proxmox_traefik_cloudflare_deploy.md`.

## Monitor
The repo now includes a drift-monitoring CLI that compares recent served
predictions from the audit log with the persisted training reference.

```bash
ckd-monitor
```

It writes artifacts to `artifacts/monitoring/`:

- `summary.json` for a quick status snapshot
- `feature_drift.csv` with per-feature drift metrics
- `recent_predictions.parquet` with the monitored recent window
- `evidently_data_drift.html` when the optional `evidently` dependency is installed

Note: only predictions generated after this update include the structured
feature payloads required for monitoring.

For a scheduled monitoring run that also writes an operational status summary
and alert report:

```bash
ckd-monitor-workflow
```

This writes:

- `artifacts/monitoring/status.json`
- `artifacts/monitoring/alerts.md`

An Airflow DAG is included at `dags/ckd_monitoring_dag.py` for daily execution.

Containerized monitoring run:

```bash
docker compose --profile monitoring run --rm ckd-monitor
```

## Docs
- `docs/junior_engineer_guide.md` is the detailed onboarding guide for understanding the architecture, code flow, libraries, and local run steps.
- `docs/model_card.md` summarizes intended use, limitations, fairness, monitoring, and compliance notes for the current implementation.
- `docs/proxmox_traefik_cloudflare_deploy.md` is the step-by-step deployment flow for a Proxmox + Traefik + Cloudflare Tunnel setup.

## Bias mitigation
Fairlearn's `ThresholdOptimizer` is wired up as a separate CLI:

```bash
ckd-mitigate --cohort path/to/cohort.parquet --sensitive-attr race
```

It writes per-group thresholds and post-mitigation per-group metrics under
`artifacts/fairness/`, leaving the production model and 0.5 threshold
unchanged. The audit (`ckd.fairness.audit`) and the mitigation step are kept
separate so the operator decides whether to adopt the fairer thresholds.

## Verify
Local verification:

```bash
make verify
```

CI:

- `.github/workflows/ci.yml` runs Ruff plus the focused pytest suite on pushes and pull requests.
