"""FastAPI inference service with an HTMX-driven clinician dashboard.

One service exposes:
  GET  /                       — clinician form (HTML)
  POST /                       — HTML fragment with risk + top SHAP factors
  POST /predict                — JSON inference endpoint
  GET  /healthz                — liveness probe
  GET  /static/...             — htmx.min.js + light styles

Auth: a single-tenant token from CKD_API_TOKEN. The JSON API expects it as a
Bearer token; the HTMX form submits it as a form field for the same validation
path, keeping the demo UI inside one service without introducing session state.
"""
import json
import os
import time
from html import escape
from pathlib import Path
from typing import Optional

import joblib
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.ensemble import HistGradientBoostingClassifier

from ckd import audit
from ckd.schemas import PatientInput, PredictionResponse, RiskFactor

try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
except ImportError:
    AnalyzerEngine = None
    AnonymizerEngine = None

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"

MODEL_DIR = Path(os.environ.get("CKD_MODEL_DIR", "artifacts/model"))
MODEL_URI = os.environ.get("CKD_MODEL_URI")
MODEL_VERSION = os.environ.get("CKD_MODEL_VERSION", "synthea-v0.1")
API_TOKEN = os.environ.get("CKD_API_TOKEN", "dev-token")
PRESIDIO_ENABLED = os.environ.get("CKD_ENABLE_PRESIDIO", "1").lower() not in {"0", "false", "no"}

RISK_BANDS = (("Low", 0.30), ("Moderate", 0.70), ("High", 1.01))
CI_Z = 1.96


def _predict_with_ci(model, X: pd.DataFrame) -> tuple[float, float, float]:
    """Return (mean_score, lower, upper). Uses CalibratedClassifierCV fold spread
    when available; otherwise the interval collapses to the point estimate."""
    folds = getattr(model, "calibrated_classifiers_", None)
    if folds and len(folds) > 1:
        probs = np.stack([fold.predict_proba(X)[:, 1] for fold in folds])
        mean = float(probs.mean())
        std = float(probs.std(ddof=0))
        lo = float(max(0.0, mean - CI_Z * std))
        hi = float(min(1.0, mean + CI_Z * std))
        return mean, lo, hi
    point = float(model.predict_proba(X)[0, 1])
    return point, point, point


def _categorize(score: float) -> str:
    for label, hi in RISK_BANDS:
        if score < hi:
            return label
    return "High"


def _load_model() -> tuple[object, list[str], HistGradientBoostingClassifier, "shap.Explainer"]:
    model = mlflow.sklearn.load_model(MODEL_URI) if MODEL_URI else joblib.load(MODEL_DIR / "model.joblib")
    feature_names = json.loads((MODEL_DIR / "feature_names.json").read_text())
    ref = pd.read_parquet(MODEL_DIR / "training_reference.parquet").set_index("id")
    y_ref = ref["y_true"].astype(int)
    X_ref = ref[feature_names].astype("float64")
    pos = int(y_ref.sum())
    neg = int((y_ref == 0).sum())
    pw = (neg / pos) if pos else 1.0
    explainer_model = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=10,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        class_weight={0: 1.0, 1: float(pw)},
        random_state=42,
    ).fit(X_ref, y_ref)
    explainer = shap.Explainer(explainer_model)
    return model, feature_names, explainer_model, explainer


def _input_to_row(patient: PatientInput, feature_names: list[str]) -> pd.DataFrame:
    payload = patient.model_dump()
    payload.pop("notes", None)
    row = {c: payload.get(c, np.nan) for c in feature_names}
    df = pd.DataFrame([row], columns=feature_names).astype("float64")
    return df


def _redact_notes(notes: str | None, analyzer, anonymizer) -> str | None:
    if not notes:
        return None
    results = analyzer.analyze(text=notes, language="en")
    if not results:
        return notes
    return anonymizer.anonymize(text=notes, analyzer_results=results).text


def _validate_token(token: str | None, detail: str = "invalid bearer token") -> str:
    if token is None or token != API_TOKEN:
        raise HTTPException(status_code=401, detail=detail)
    return f"token:{token[:6]}"


def _coerce_form_value(value: object) -> float | str:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return ""
    try:
        return float(stripped)
    except ValueError:
        return stripped


def _patient_from_form(form) -> tuple[PatientInput, str]:
    api_token = str(form.get("api_token", "")).strip() or None
    user_id = _validate_token(api_token, detail="invalid clinician token")

    data = {
        key: _coerce_form_value(value)
        for key, value in form.items()
        if key != "api_token"
    }
    data = {key: value for key, value in data.items() if value != ""}

    if "sex" in data:
        data["sex_male"] = 1 if str(data.pop("sex")).upper().startswith("M") else 0
    if "race" in data:
        race_field = f"race_{str(data.pop('race')).lower()}"
        if race_field in PatientInput.model_fields:
            data[race_field] = 1

    notes = data.get("notes")
    if isinstance(notes, str):
        notes = notes.strip()
        if notes:
            data["notes"] = notes
        else:
            data.pop("notes", None)

    return PatientInput(**data), user_id


def create_app() -> FastAPI:
    app = FastAPI(title="CKD Progression Risk API", version=MODEL_VERSION)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    bearer = HTTPBearer(auto_error=False)

    state = app.state
    state.model, state.feature_names, state.explainer_model, state.explainer = _load_model()

    if PRESIDIO_ENABLED and AnalyzerEngine is not None and AnonymizerEngine is not None:
        try:
            state.analyzer = AnalyzerEngine()
            state.anonymizer = AnonymizerEngine()
        except Exception:
            state.analyzer = None
            state.anonymizer = None
    else:
        state.analyzer = None
        state.anonymizer = None

    def auth(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> str:
        return _validate_token(None if creds is None else creds.credentials)

    def _predict(patient: PatientInput, user_id: str) -> PredictionResponse:
        t0 = time.perf_counter()
        x = _input_to_row(patient, state.feature_names)
        prob, ci_lo, ci_hi = _predict_with_ci(state.model, x)
        category = _categorize(prob)

        sv = state.explainer(x)
        values = sv.values[0]
        if values.ndim == 2:
            values = values[:, 1]
        order = np.argsort(np.abs(values))[::-1][:5]
        top = [
            RiskFactor(
                feature=state.feature_names[i],
                value=None if pd.isna(x.iloc[0, i]) else float(x.iloc[0, i]),
                shap=float(values[i]),
            )
            for i in order
        ]

        redacted = None
        if patient.notes and state.analyzer is not None:
            redacted = _redact_notes(patient.notes, state.analyzer, state.anonymizer)

        latency_ms = (time.perf_counter() - t0) * 1000
        audit.log_prediction(
            user_id=user_id,
            payload=patient.model_dump(exclude={"notes"}),
            risk_score=prob,
            risk_category=category,
            latency_ms=latency_ms,
            redacted_notes=redacted,
            model_version=MODEL_VERSION,
        )

        return PredictionResponse(
            risk_score=prob,
            risk_category=category,
            confidence_interval=[ci_lo, ci_hi],
            top_factors=top,
            model_version=MODEL_VERSION,
        )

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "status": "ok",
            "model_version": MODEL_VERSION,
            "model_source": MODEL_URI or str(MODEL_DIR / "model.joblib"),
        }

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html", {"version": MODEL_VERSION})

    @app.post("/predict", response_model=PredictionResponse)
    def predict_json(patient: PatientInput, user_id: str = Depends(auth)) -> PredictionResponse:
        return _predict(patient, user_id)

    @app.post("/", response_class=HTMLResponse)
    @app.post("/predict/form", response_class=HTMLResponse, include_in_schema=False)
    async def predict_form(request: Request) -> HTMLResponse:
        form = await request.form()
        try:
            patient, user_id = _patient_from_form(form)
        except HTTPException as exc:
            return HTMLResponse(
                f'<div class="error">{escape(str(exc.detail))}</div>',
                status_code=exc.status_code,
            )
        except Exception as exc:
            return HTMLResponse(
                f'<div class="error">Invalid input: {escape(str(exc))}</div>',
                status_code=400,
            )

        result = _predict(patient, user_id=user_id)
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "result": result,
                "score_pct": round(result.risk_score * 100, 1),
                "ci_lo_pct": round(result.confidence_interval[0] * 100, 1),
                "ci_hi_pct": round(result.confidence_interval[1] * 100, 1),
            },
        )

    return app


app = create_app()


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("ckd.serve:app", host=host, port=port)


if __name__ == "__main__":
    main()
