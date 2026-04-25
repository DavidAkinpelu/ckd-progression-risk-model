# CKD Progression Risk Model

End-to-end ML pipeline predicting progression from Stage 3 CKD to Stage 4/5 within 12 months.

## Status
Track A (Synthea synthetic data) — in progress. Track B (CRIC real cohort) — application pending.

## Layout
- `src/ckd/` — Python package: cohort, features, train, eval, fairness, serve
- `data/` — gitignored: raw Synthea output, processed cohorts
- `notebooks/` — exploratory EDA
- `artifacts/` — model artifacts, figures, SHAP plots
- `tests/` — pytest

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[fairness,serve,monitor,dashboard,dev]"
make synthea          # generate synthetic cohort
python -m ckd.cohort  # build labeled cohort
python -m ckd.train   # train + log to MLflow
```

See `PROJECT_2_CKD_Risk_Model.md` for the full spec.
