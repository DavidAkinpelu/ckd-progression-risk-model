"""Pydantic schemas for the inference API.

`PatientInput` mirrors the feature columns the model was trained on, but every
field is optional. Missing values are treated as NaN; HistGradientBoosting
handles them natively.
"""
from typing import Optional
from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    age: Optional[float] = Field(None, ge=0, le=120)
    sex_male: Optional[int] = Field(None, ge=0, le=1)

    race_white: Optional[int] = 0
    race_black: Optional[int] = 0
    race_asian: Optional[int] = 0
    race_other: Optional[int] = 0
    race_native: Optional[int] = 0
    eth_hispanic: Optional[int] = 0
    eth_nonhispanic: Optional[int] = 0

    lab_egfr: Optional[float] = None
    lab_creatinine: Optional[float] = None
    lab_bun: Optional[float] = None
    lab_albumin: Optional[float] = None
    lab_hemoglobin: Optional[float] = None
    lab_sbp: Optional[float] = None
    lab_dbp: Optional[float] = None
    lab_hba1c: Optional[float] = None
    lab_glucose: Optional[float] = None
    lab_total_cholesterol: Optional[float] = None
    lab_ldl: Optional[float] = None
    lab_hdl: Optional[float] = None
    lab_bmi: Optional[float] = None

    egfr_slope_per_year: Optional[float] = None
    egfr_std: Optional[float] = None
    egfr_n_measurements: Optional[float] = None

    cm_diabetes: Optional[int] = 0
    cm_hypertension: Optional[int] = 0
    cm_heart_failure: Optional[int] = 0
    cm_cad: Optional[int] = 0
    cm_stroke: Optional[int] = 0
    cm_obesity: Optional[int] = 0
    cm_copd: Optional[int] = 0
    cm_anemia: Optional[int] = 0
    cm_smoker: Optional[int] = 0
    cm_diabetic_nephropathy: Optional[int] = 0
    cm_charlson_score: Optional[float] = None

    med_acei_arb: Optional[int] = 0
    med_diuretic: Optional[int] = 0
    med_nsaid: Optional[int] = 0
    med_statin: Optional[int] = 0
    med_sglt2: Optional[int] = 0
    med_metformin: Optional[int] = 0
    med_insulin: Optional[int] = 0
    med_beta_blocker: Optional[int] = 0

    notes: Optional[str] = Field(
        None,
        description="Optional free-text clinical notes; redacted before logging.",
    )


class RiskFactor(BaseModel):
    feature: str
    value: Optional[float]
    shap: float


class PredictionResponse(BaseModel):
    risk_score: float
    risk_category: str
    confidence_interval: list[float] = Field(
        ...,
        description="[lower, upper] 95% interval. Equal to [score, score] when the model has no calibration ensemble.",
        min_length=2,
        max_length=2,
    )
    top_factors: list[RiskFactor]
    model_version: str
