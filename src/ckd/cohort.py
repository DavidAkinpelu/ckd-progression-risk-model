"""Build the Stage-3 CKD cohort with a 12-month progression label.

Inclusion:
  - First Stage-3 CKD diagnosis (SNOMED 433144002) is the index date
  - Age >= 18 at index
  - At least one eGFR observation in [-365, 0] days of index (baseline)
  - At least 365 days of follow-up data after index (i.e. patient still
    has any record >= index + 365 days, or died after; we keep deaths
    within the window since CKD-related death is a competing event)

Progression label (positive class):
  Within (index, index + 365] days, ANY of:
    - Stage 4 / 5 / ESRD diagnosis (SNOMED 431857002 / 433146009 / 46177005)
    - Kidney transplant awaiting/history (698306007 / 161665007)
    - Any eGFR observation < 30
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from ckd import codes
from ckd.io import load_synthea

FOLLOWUP_DAYS = 365
BASELINE_LOOKBACK_DAYS = 365


@dataclass
class CohortResult:
    cohort: pd.DataFrame
    n_screened: int
    n_stage3: int
    n_after_age: int
    n_after_baseline: int
    n_after_followup: int


def _age_years(birthdate: pd.Series, ref_date: pd.Series) -> pd.Series:
    return ((ref_date - birthdate).dt.days / 365.25).astype(float)


def _insurance_type(encounters: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    base = cohort[["id"]].copy()
    if encounters.empty:
        base["insurance_type"] = "unknown"
        return base

    joined = encounters.drop(columns=["id"], errors="ignore").merge(
        cohort[["id", "index_date"]],
        left_on="patient",
        right_on="id",
        how="inner",
    )
    if "start" in joined.columns:
        joined = joined[joined["start"] <= joined["index_date"]]
    if joined.empty:
        base["insurance_type"] = "unknown"
        return base

    sort_col = "start" if "start" in joined.columns else "index_date"
    latest = joined.sort_values(sort_col).groupby("id", as_index=False).tail(1).copy()

    if "payer_coverage" in latest.columns:
        coverage = pd.to_numeric(latest["payer_coverage"], errors="coerce")
        latest["insurance_type"] = np.where(
            coverage > 0,
            "insured",
            np.where(coverage == 0, "self_pay_or_uninsured", "unknown"),
        )
    elif "payer" in latest.columns:
        payer = latest["payer"].astype("string").fillna("unknown").str.strip()
        latest["insurance_type"] = payer.where(payer.ne(""), "unknown")
    else:
        latest["insurance_type"] = "unknown"

    return base.merge(latest[["id", "insurance_type"]], on="id", how="left").fillna(
        {"insurance_type": "unknown"}
    )


def build_cohort(synthea_csv_dir: str | Path) -> CohortResult:
    tables = load_synthea(synthea_csv_dir)
    patients = tables["patients"]
    conditions = tables["conditions"]
    observations = tables["observations"]
    encounters = tables["encounters"]

    n_screened = len(patients)

    stage3 = conditions[conditions["code"].astype(str) == codes.CKD_STAGE["3"]]
    if stage3.empty:
        return CohortResult(pd.DataFrame(), n_screened, 0, 0, 0, 0)

    index = (
        stage3.sort_values("start")
        .groupby("patient", as_index=False)["start"]
        .first()
        .rename(columns={"patient": "id", "start": "index_date"})
    )
    n_stage3 = len(index)

    coh = index.merge(
        patients[["id", "birthdate", "deathdate", "race", "ethnicity", "gender"]],
        on="id",
        how="left",
    )
    coh["age"] = _age_years(coh["birthdate"], coh["index_date"])
    coh = coh[coh["age"] >= 18].copy()
    n_after_age = len(coh)

    egfr = observations[observations["code"].astype(str) == codes.LOINC["egfr"]].copy()
    egfr["value"] = pd.to_numeric(egfr["value"], errors="coerce")
    egfr = egfr.dropna(subset=["value"])

    egfr_idx = egfr.merge(coh[["id", "index_date"]], left_on="patient", right_on="id", how="inner")
    egfr_idx["delta_days"] = (egfr_idx["date"] - egfr_idx["index_date"]).dt.days

    has_baseline_egfr = egfr_idx[
        egfr_idx["delta_days"].between(-BASELINE_LOOKBACK_DAYS, 0, inclusive="both")
    ]["id"].unique()
    coh = coh[coh["id"].isin(has_baseline_egfr)].copy()
    n_after_baseline = len(coh)

    last_event = pd.concat(
        [
            observations.groupby("patient")["date"].max().rename("last_obs"),
            conditions.groupby("patient")["start"].max().rename("last_cond"),
        ],
        axis=1,
    )
    last_event["last_any"] = last_event[["last_obs", "last_cond"]].max(axis=1)
    coh = coh.merge(last_event[["last_any"]], left_on="id", right_index=True, how="left")
    coh["followup_days"] = (coh["last_any"] - coh["index_date"]).dt.days
    coh["died_during_followup"] = (
        coh["deathdate"].notna()
        & ((coh["deathdate"] - coh["index_date"]).dt.days.between(0, FOLLOWUP_DAYS))
    )
    coh = coh[(coh["followup_days"] >= FOLLOWUP_DAYS) | coh["died_during_followup"]].copy()
    n_after_followup = len(coh)

    progression_codes = set(codes.PROGRESSION_CONDITION_CODES)
    cond_prog = conditions[conditions["code"].astype(str).isin(progression_codes)]
    cond_prog = cond_prog.merge(
        coh[["id", "index_date"]], left_on="patient", right_on="id", how="inner"
    )
    cond_prog["delta_days"] = (cond_prog["start"] - cond_prog["index_date"]).dt.days
    cond_prog_pts = cond_prog[cond_prog["delta_days"].between(1, FOLLOWUP_DAYS)]["id"].unique()

    egfr_prog_pts = egfr_idx[
        (egfr_idx["delta_days"].between(1, FOLLOWUP_DAYS)) & (egfr_idx["value"] < 30)
    ]["id"].unique()

    progressed = set(cond_prog_pts) | set(egfr_prog_pts)
    coh["progressed"] = coh["id"].isin(progressed).astype(int)
    coh = coh.merge(_insurance_type(encounters, coh), on="id", how="left")

    coh = coh[
        [
            "id",
            "index_date",
            "age",
            "gender",
            "race",
            "ethnicity",
            "insurance_type",
            "followup_days",
            "died_during_followup",
            "progressed",
        ]
    ].reset_index(drop=True)

    return CohortResult(
        cohort=coh,
        n_screened=n_screened,
        n_stage3=n_stage3,
        n_after_age=n_after_age,
        n_after_baseline=n_after_baseline,
        n_after_followup=n_after_followup,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthea-csv", required=True, help="Path to Synthea CSV output dir")
    parser.add_argument("--out", required=True, help="Output parquet path")
    args = parser.parse_args()

    result = build_cohort(args.synthea_csv)

    print(f"Screened:                {result.n_screened:>6}")
    print(f"With Stage-3 CKD:        {result.n_stage3:>6}")
    print(f"  + age >= 18:           {result.n_after_age:>6}")
    print(f"  + baseline eGFR:       {result.n_after_baseline:>6}")
    print(f"  + 12mo follow-up:      {result.n_after_followup:>6}")
    if not result.cohort.empty:
        rate = result.cohort["progressed"].mean()
        print(f"Progression rate:        {rate:.1%} ({result.cohort['progressed'].sum()}/{len(result.cohort)})")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        result.cohort.to_parquet(args.out, index=False)
        print(f"Wrote cohort to {args.out}")
    else:
        print("No cohort produced.")


if __name__ == "__main__":
    main()
