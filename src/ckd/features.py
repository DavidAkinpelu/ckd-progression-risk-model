"""Feature engineering for the CKD cohort.

All features are computed at or before the index date (no look-ahead).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ckd import codes
from ckd.io import load_synthea

BASELINE_LOOKBACK_DAYS = 365
MED_LOOKBACK_DAYS = 180


def _latest_obs_value(
    obs: pd.DataFrame,
    cohort: pd.DataFrame,
    loinc: str,
    name: str,
) -> pd.DataFrame:
    sub = obs[obs["code"].astype(str) == loinc].copy()
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["value"])
    j = sub.merge(cohort[["id", "index_date"]], left_on="patient", right_on="id", how="inner")
    j["delta"] = (j["date"] - j["index_date"]).dt.days
    j = j[j["delta"].between(-BASELINE_LOOKBACK_DAYS, 0)]
    if j.empty:
        return cohort[["id"]].assign(**{name: np.nan})
    j = j.sort_values("delta").groupby("id", as_index=False).tail(1)
    return j[["id", "value"]].rename(columns={"value": name})


def _egfr_dynamics(obs: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Slope (units/year), std, and count of eGFR in baseline window."""
    sub = obs[obs["code"].astype(str) == codes.LOINC["egfr"]].copy()
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["value"])
    j = sub.merge(cohort[["id", "index_date"]], left_on="patient", right_on="id", how="inner")
    j["delta"] = (j["date"] - j["index_date"]).dt.days
    j = j[j["delta"].between(-BASELINE_LOOKBACK_DAYS, 0)]

    out = []
    for pid, grp in j.groupby("id"):
        n = len(grp)
        std = grp["value"].std() if n >= 2 else 0.0
        if n >= 2 and grp["delta"].nunique() >= 2:
            x = grp["delta"].to_numpy(dtype=float)
            y = grp["value"].to_numpy(dtype=float)
            slope_per_day = np.polyfit(x, y, 1)[0]
            slope_per_year = slope_per_day * 365.25
        else:
            slope_per_year = 0.0
        out.append((pid, slope_per_year, std, n))
    df = pd.DataFrame(out, columns=["id", "egfr_slope_per_year", "egfr_std", "egfr_n_measurements"])
    return cohort[["id"]].merge(df, on="id", how="left").fillna(
        {"egfr_slope_per_year": 0.0, "egfr_std": 0.0, "egfr_n_measurements": 0}
    )


def _comorbidities(conditions: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    j = conditions.merge(cohort[["id", "index_date"]], left_on="patient", right_on="id", how="inner")
    j = j[j["start"] <= j["index_date"]]
    j["code_str"] = j["code"].astype(str)

    out = cohort[["id"]].copy()
    for name, code_set in codes.COMORBIDITIES.items():
        flag = j[j["code_str"].isin(code_set)]["id"].unique()
        out[f"cm_{name}"] = out["id"].isin(flag).astype(int)

    out["cm_diabetic_nephropathy"] = out["id"].isin(
        j[j["code_str"] == codes.DIABETIC_NEPHROPATHY]["id"].unique()
    ).astype(int)
    return out


CCI_COMORBIDITY_WEIGHTS = (
    ("cm_heart_failure", 1),
    ("cm_cad", 1),
    ("cm_stroke", 1),
    ("cm_copd", 1),
    ("cm_diabetes", 1),
    ("cm_diabetic_nephropathy", 2),
)
CCI_BASELINE = 2


def _charlson_index(feats: pd.DataFrame) -> pd.Series:
    """Charlson Comorbidity Index restricted to features available in this cohort.

    Baseline +2 reflects moderate-to-severe renal disease (every cohort patient
    is Stage-3 CKD). Diabetic nephropathy gets weight 2 (diabetes with end-organ
    damage). Age weights follow the age-adjusted CCI: 50–59:+1, 60–69:+2,
    70–79:+3, 80+:+4.
    """
    score = pd.Series(CCI_BASELINE, index=feats.index, dtype="int64")
    for col, weight in CCI_COMORBIDITY_WEIGHTS:
        if col in feats.columns:
            score = score + feats[col].fillna(0).astype(int) * weight
    age = feats["age"].fillna(0).to_numpy()
    age_weight = np.where(
        age >= 80, 4,
        np.where(age >= 70, 3, np.where(age >= 60, 2, np.where(age >= 50, 1, 0))),
    )
    return score + pd.Series(age_weight, index=feats.index, dtype="int64")


def _medications(meds: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    j = meds.merge(cohort[["id", "index_date"]], left_on="patient", right_on="id", how="inner")
    j["start_delta"] = (j["start"] - j["index_date"]).dt.days
    j["stop_delta"] = (j["stop"].fillna(j["index_date"]) - j["index_date"]).dt.days
    active = j[(j["start_delta"] <= 0) & (j["stop_delta"] >= -MED_LOOKBACK_DAYS)].copy()
    active["desc_lower"] = active["description"].fillna("").str.lower()

    out = cohort[["id"]].copy()
    for klass, kws in codes.MED_KEYWORDS.items():
        pattern = "|".join(kws)
        pts = active[active["desc_lower"].str.contains(pattern, regex=True)]["id"].unique()
        out[f"med_{klass}"] = out["id"].isin(pts).astype(int)
    return out


def build_features(synthea_csv_dir: str | Path, cohort: pd.DataFrame) -> pd.DataFrame:
    tables = load_synthea(synthea_csv_dir)
    obs = tables["observations"]
    cond = tables["conditions"]
    meds = tables["medications"]

    feats = cohort[
        ["id", "age", "gender", "race", "ethnicity", "progressed", "index_date"]
    ].copy()

    feats["sex_male"] = (feats["gender"] == "M").astype(int)
    feats = pd.concat(
        [feats, pd.get_dummies(feats["race"], prefix="race", dtype=int)], axis=1
    )
    feats = pd.concat(
        [feats, pd.get_dummies(feats["ethnicity"], prefix="eth", dtype=int)], axis=1
    )

    for label, loinc in codes.LOINC.items():
        feats = feats.merge(_latest_obs_value(obs, cohort, loinc, f"lab_{label}"), on="id", how="left")

    feats = feats.merge(_egfr_dynamics(obs, cohort), on="id", how="left")
    feats = feats.merge(_comorbidities(cond, cohort), on="id", how="left")
    feats = feats.merge(_medications(meds, cohort), on="id", how="left")
    feats["cm_charlson_score"] = _charlson_index(feats)

    return feats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthea-csv", required=True)
    parser.add_argument("--cohort", required=True, help="Parquet from ckd.cohort")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cohort = pd.read_parquet(args.cohort)
    feats = build_features(args.synthea_csv, cohort)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out, index=False)

    print(f"Rows: {len(feats)}  cols: {len(feats.columns)}")
    print(f"Positive rate: {feats['progressed'].mean():.1%}")
    miss = feats.isna().mean().sort_values(ascending=False)
    print("\nTop missingness:")
    print(miss[miss > 0].head(10).to_string())


if __name__ == "__main__":
    main()
