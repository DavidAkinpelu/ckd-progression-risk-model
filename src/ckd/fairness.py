"""Fairness audit by demographic subgroup.

Reads `artifacts/test_predictions.parquet` and joins to the cohort to attach
race, sex, ethnicity, age band. Computes per-group AUC, AP, Brier, FPR, FNR,
selection rate, and equalized-odds difference (Fairlearn).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def _safe_ap(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return average_precision_score(y_true, y_prob)


def _age_band(age: float) -> str:
    if pd.isna(age):
        return "unknown"
    if age < 50:
        return "<50"
    if age < 65:
        return "50-64"
    if age < 75:
        return "65-74"
    return "75+"


def audit(
    cohort_path: str,
    test_predictions_path: str,
    artifacts_dir: str,
    threshold: float = 0.5,
) -> dict:
    cohort = pd.read_parquet(cohort_path)
    preds = pd.read_parquet(test_predictions_path)

    if "id" not in preds.columns:
        preds = preds.reset_index(drop=True)
        # fall back to age-only join via row alignment is unsafe; require id later
        # for now, derive sensitive features from the preds itself if possible
        df = preds.copy()
        df["sex_male"] = df.get("sex_male", np.nan)
        df["age"] = df.get("age", np.nan)
        df["race"] = "all"
        df["ethnicity"] = "all"
    else:
        df = preds.merge(
            cohort[["id", "age", "gender", "race", "ethnicity"]],
            on="id",
            how="left",
            suffixes=("", "_c"),
        )

    # If cohort merge wasn't possible, use what's in features
    if "race" not in df.columns:
        df["race"] = "all"
    if "ethnicity" not in df.columns:
        df["ethnicity"] = "all"
    if "gender" in df.columns:
        df["sex"] = df["gender"]
    elif "sex_male" in df.columns:
        df["sex"] = df["sex_male"].map({1: "M", 0: "F"})
    else:
        df["sex"] = "all"

    df["age_band"] = df["age"].map(_age_band)
    df["y_pred"] = (df["y_prob"] >= threshold).astype(int)

    summary_rows = []
    for attr in ["sex", "race", "ethnicity", "age_band"]:
        for grp, sub in df.groupby(attr):
            if len(sub) == 0:
                continue
            row = {
                "attribute": attr,
                "group": grp,
                "n": int(len(sub)),
                "positive_rate": float(sub["y_true"].mean()),
                "selection_rate": float(sub["y_pred"].mean()),
                "auc": _safe_auc(sub["y_true"], sub["y_prob"]),
                "ap": _safe_ap(sub["y_true"], sub["y_prob"]),
                "brier": float(brier_score_loss(sub["y_true"], sub["y_prob"]))
                if len(sub) > 0
                else np.nan,
                "fpr": float(false_positive_rate(sub["y_true"], sub["y_pred"]))
                if (sub["y_true"] == 0).any()
                else np.nan,
                "fnr": float(false_negative_rate(sub["y_true"], sub["y_pred"]))
                if (sub["y_true"] == 1).any()
                else np.nan,
            }
            summary_rows.append(row)
    per_group = pd.DataFrame(summary_rows)

    eod = {}
    for attr in ["sex", "race", "ethnicity", "age_band"]:
        if df[attr].nunique() < 2:
            continue
        try:
            eod[attr] = float(
                equalized_odds_difference(
                    df["y_true"], df["y_pred"], sensitive_features=df[attr]
                )
            )
        except (ValueError, ZeroDivisionError):
            eod[attr] = np.nan

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    per_group.to_csv(artifacts / "fairness_per_group.csv", index=False)
    pd.Series(eod, name="equalized_odds_difference").to_csv(
        artifacts / "fairness_equalized_odds.csv"
    )

    figs = artifacts / "figures"
    figs.mkdir(exist_ok=True)
    for attr in ["sex", "race", "age_band"]:
        sub = per_group[per_group["attribute"] == attr]
        if len(sub) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        sub_sorted = sub.sort_values("group")
        x = np.arange(len(sub_sorted))
        w = 0.35
        ax.bar(x - w / 2, sub_sorted["fpr"], w, label="FPR")
        ax.bar(x + w / 2, sub_sorted["fnr"], w, label="FNR")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(sub_sorted["group"], sub_sorted["n"])])
        ax.set_title(f"FPR / FNR by {attr}")
        ax.set_ylabel("Rate")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figs / f"fairness_{attr}.png", dpi=120)
        plt.close(fig)

    return {"per_group": per_group, "equalized_odds_difference": eod}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    result = audit(args.cohort, args.predictions, args.artifacts, args.threshold)

    pg = result["per_group"]
    print("Per-group metrics:")
    print(pg.to_string(index=False))
    print("\nEqualized-odds difference (max(FPR, FNR) gap across groups):")
    for k, v in result["equalized_odds_difference"].items():
        print(f"  {k:>12}: {v:.4f}" if isinstance(v, float) else f"  {k:>12}: {v}")


if __name__ == "__main__":
    main()
