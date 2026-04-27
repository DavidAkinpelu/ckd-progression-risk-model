"""Fairness audit by demographic subgroup."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from aequitas.bias import Bias
    from aequitas.group import Group
except ImportError:
    Bias = None
    Group = None

SENSITIVE_ATTRS = ["sex", "race", "ethnicity", "age_band", "insurance_type"]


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


def _expected_calibration_error(y_true: pd.Series, y_prob: pd.Series, n_bins: int = 10) -> float:
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_prob = pd.Series(y_prob).reset_index(drop=True)
    valid = y_prob.notna() & y_true.notna()
    y_true = y_true[valid]
    y_prob = y_prob[valid]
    if y_true.empty:
        return np.nan
    n_bins = max(1, min(n_bins, len(y_true)))
    bins = pd.qcut(y_prob.rank(method="first"), q=n_bins, duplicates="drop")
    ece = 0.0
    for _, group in y_true.groupby(bins, observed=False):
        probs = y_prob.loc[group.index]
        ece += abs(float(probs.mean()) - float(group.mean())) * (len(group) / len(y_true))
    return float(ece)


def _prepare_audit_frame(cohort: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    if "id" not in preds.columns:
        preds = preds.reset_index(drop=True)
        df = preds.copy()
        df["sex_male"] = df.get("sex_male", np.nan)
        df["age"] = df.get("age", np.nan)
        df["race"] = "all"
        df["ethnicity"] = "all"
        df["insurance_type"] = "unknown"
    else:
        extra_cols = ["id", "age", "gender", "race", "ethnicity"]
        if "insurance_type" in cohort.columns:
            extra_cols.append("insurance_type")
        df = preds.merge(
            cohort[extra_cols],
            on="id",
            how="left",
            suffixes=("", "_c"),
        )

    if "race" not in df.columns:
        df["race"] = "all"
    if "ethnicity" not in df.columns:
        df["ethnicity"] = "all"
    if "insurance_type" not in df.columns:
        df["insurance_type"] = "unknown"
    if "gender" in df.columns:
        df["sex"] = df["gender"]
    elif "sex_male" in df.columns:
        df["sex"] = df["sex_male"].map({1: "M", 0: "F"})
    else:
        df["sex"] = "all"

    for attr in ["sex", "race", "ethnicity", "insurance_type"]:
        df[attr] = df[attr].astype("string").fillna("unknown").replace({"": "unknown"})
    df["age_band"] = df["age"].map(_age_band)
    df["y_pred"] = (df["y_prob"] >= 0.5).astype(int)
    return df


def _per_group_metrics(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    df = df.copy()
    df["y_pred"] = (df["y_prob"] >= threshold).astype(int)
    summary_rows = []
    for attr in SENSITIVE_ATTRS:
        for grp, sub in df.groupby(attr):
            if len(sub) == 0:
                continue
            mean_pred = float(sub["y_prob"].mean())
            observed = float(sub["y_true"].mean())
            row = {
                "attribute": attr,
                "group": grp,
                "n": int(len(sub)),
                "positive_rate": observed,
                "selection_rate": float(sub["y_pred"].mean()),
                "auc": _safe_auc(sub["y_true"], sub["y_prob"]),
                "ap": _safe_ap(sub["y_true"], sub["y_prob"]),
                "brier": float(brier_score_loss(sub["y_true"], sub["y_prob"])),
                "fpr": float(false_positive_rate(sub["y_true"], sub["y_pred"]))
                if (sub["y_true"] == 0).any()
                else np.nan,
                "fnr": float(false_negative_rate(sub["y_true"], sub["y_pred"]))
                if (sub["y_true"] == 1).any()
                else np.nan,
                "mean_pred": mean_pred,
                "calibration_gap": mean_pred - observed,
                "ece": _expected_calibration_error(sub["y_true"], sub["y_prob"]),
            }
            summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def _gap_summary(per_group: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for attr, sub in per_group.groupby("attribute"):
        if len(sub) < 2:
            continue
        rows.append(
            {
                "attribute": attr,
                "groups": int(len(sub)),
                "n_min": int(sub["n"].min()),
                "n_max": int(sub["n"].max()),
                "auc_gap": float(sub["auc"].max() - sub["auc"].min()) if sub["auc"].notna().any() else np.nan,
                "ap_gap": float(sub["ap"].max() - sub["ap"].min()) if sub["ap"].notna().any() else np.nan,
                "brier_gap": float(sub["brier"].max() - sub["brier"].min()) if sub["brier"].notna().any() else np.nan,
                "fpr_gap": float(sub["fpr"].max() - sub["fpr"].min()) if sub["fpr"].notna().any() else np.nan,
                "fnr_gap": float(sub["fnr"].max() - sub["fnr"].min()) if sub["fnr"].notna().any() else np.nan,
                "selection_rate_gap": float(sub["selection_rate"].max() - sub["selection_rate"].min()),
                "max_abs_calibration_gap": float(sub["calibration_gap"].abs().max()),
                "ece_gap": float(sub["ece"].max() - sub["ece"].min()) if sub["ece"].notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _equalized_odds(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    y_pred = (df["y_prob"] >= threshold).astype(int)
    for attr in SENSITIVE_ATTRS:
        if attr not in df.columns or df[attr].nunique(dropna=False) < 2:
            continue
        try:
            eod = float(equalized_odds_difference(df["y_true"], y_pred, sensitive_features=df[attr]))
        except (ValueError, ZeroDivisionError):
            eod = np.nan
        rows.append({"attribute": attr, "equalized_odds_difference": eod})
    return pd.DataFrame(rows)


def _aequitas_report(df: pd.DataFrame, out_dir: Path) -> str:
    if Group is None or Bias is None:
        return "aequitas_not_installed"

    bias_df = pd.DataFrame(
        {
            "score": df["y_pred"],
            "label_value": df["y_true"],
            "race": df["race"],
            "sex": df["sex"],
            "age_band": df["age_band"],
            "insurance_type": df["insurance_type"],
        }
    )
    try:
        xtab, _ = Group().get_crosstabs(bias_df)
        disparity = Bias().get_disparity_predefined_groups(
            xtab,
            original_df=bias_df,
            ref_groups_dict={"race": "white", "sex": "M"},
            alpha=0.05,
        )
        disparity.to_csv(out_dir / "fairness_aequitas.csv", index=False)
    except Exception as exc:
        return f"aequitas_failed: {exc}"
    return "ok"


def _write_recommendations(gaps: pd.DataFrame, eod: pd.DataFrame, out_path: Path) -> list[str]:
    recommendations = []
    if gaps.empty:
        recommendations.append("No subgroup gaps could be computed from the available predictions.")
    else:
        worst_calibration = gaps.sort_values("max_abs_calibration_gap", ascending=False).iloc[0]
        if worst_calibration["max_abs_calibration_gap"] >= 0.10:
            recommendations.append(
                f"Review subgroup calibration for {worst_calibration['attribute']}; maximum absolute calibration gap is "
                f"{worst_calibration['max_abs_calibration_gap']:.3f}."
            )
        worst_selection = gaps.sort_values("selection_rate_gap", ascending=False).iloc[0]
        if worst_selection["selection_rate_gap"] >= 0.15:
            recommendations.append(
                f"Review threshold disparity for {worst_selection['attribute']}; selection-rate gap is "
                f"{worst_selection['selection_rate_gap']:.3f}."
            )
        worst_auc = gaps.sort_values("auc_gap", ascending=False).iloc[0]
        if pd.notna(worst_auc["auc_gap"]) and worst_auc["auc_gap"] >= 0.05:
            recommendations.append(
                f"Investigate performance disparity for {worst_auc['attribute']}; AUC gap is {worst_auc['auc_gap']:.3f}."
            )
    if not eod.empty:
        worst_eod = eod.sort_values("equalized_odds_difference", ascending=False).iloc[0]
        if pd.notna(worst_eod["equalized_odds_difference"]) and worst_eod["equalized_odds_difference"] >= 0.10:
            recommendations.append(
                f"Consider post-processing mitigation for {worst_eod['attribute']}; equalized-odds difference is "
                f"{worst_eod['equalized_odds_difference']:.3f}."
            )
    if not recommendations:
        recommendations.append("No subgroup disparity exceeded the current heuristic review thresholds.")

    out_path.write_text("\n".join(f"- {line}" for line in recommendations) + "\n")
    return recommendations


def _plot_gap_summary(gaps: pd.DataFrame, figs: Path) -> None:
    if gaps.empty:
        return
    plot_cols = ["auc_gap", "fpr_gap", "fnr_gap", "selection_rate_gap", "max_abs_calibration_gap"]
    available = [col for col in plot_cols if col in gaps.columns]
    if not available:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(gaps))
    width = 0.15
    for idx, col in enumerate(available):
        ax.bar(x + (idx - (len(available) - 1) / 2) * width, gaps[col], width, label=col)
    ax.set_xticks(x)
    ax.set_xticklabels(gaps["attribute"])
    ax.set_ylabel("Gap")
    ax.set_title("Fairness gap summary by attribute")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "fairness_gap_summary.png", dpi=120)
    plt.close(fig)


class _PrefitThresholdEstimator(ClassifierMixin, BaseEstimator):
    """Wraps a fitted classifier so ThresholdOptimizer(prefit=True) accepts it.

    ThresholdOptimizer needs a ``predict_proba``-compatible estimator. We pass
    the calibrated production model through directly; this wrapper sidesteps
    the `fit` step ThresholdOptimizer would otherwise drive when prefit=False,
    and inherits sklearn's tag protocol via the mixins.
    """

    def __init__(self, model=None) -> None:
        self.model = model

    def fit(self, *_args, **_kwargs) -> "_PrefitThresholdEstimator":
        if self.model is not None:
            self.classes_ = getattr(self.model, "classes_", np.array([0, 1]))
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return self.model is not None

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def _per_group_threshold_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    sensitive: pd.Series,
) -> pd.DataFrame:
    rows = []
    for group, idx in sensitive.groupby(sensitive).groups.items():
        sub_true = y_true.loc[idx]
        sub_pred = y_pred.loc[idx]
        rows.append(
            {
                "group": group,
                "n": int(len(sub_true)),
                "selection_rate": float(sub_pred.mean()),
                "fpr": float(false_positive_rate(sub_true, sub_pred))
                if (sub_true == 0).any()
                else np.nan,
                "fnr": float(false_negative_rate(sub_true, sub_pred))
                if (sub_true == 1).any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("group")


def mitigate_thresholds(
    model_path: str | Path,
    cohort_path: str | Path,
    train_features_path: str | Path,
    test_predictions_path: str | Path,
    artifacts_dir: str | Path,
    sensitive_attr: str = "race",
    constraint: str = "equalized_odds",
) -> dict:
    """Fit a Fairlearn ThresholdOptimizer on training features, evaluate on test.

    Writes per-group selected thresholds and post-mitigation per-group metrics
    so an operator can inspect the trade-off before adopting the policy.
    """
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    model = joblib.load(Path(model_path))
    cohort = pd.read_parquet(cohort_path)
    train = pd.read_parquet(train_features_path)
    test_preds = pd.read_parquet(test_predictions_path)

    feature_cols = [c for c in train.columns if c not in {"id", "y_true", "index_date"}]
    train = train.merge(cohort[["id", sensitive_attr]], on="id", how="left")
    train_sensitive = train[sensitive_attr].astype("string").fillna("unknown")
    test = test_preds.merge(cohort[["id", sensitive_attr]], on="id", how="left")
    test_sensitive = test[sensitive_attr].astype("string").fillna("unknown")

    train_label_counts = train.groupby(train_sensitive)["y_true"].agg(["count", "nunique"])
    viable_groups = train_label_counts[
        (train_label_counts["count"] >= 5) & (train_label_counts["nunique"] >= 2)
    ].index.tolist()
    dropped_groups = sorted(set(train_label_counts.index) - set(viable_groups))
    if not viable_groups or len(viable_groups) < 2:
        return {
            "status": "insufficient_groups",
            "sensitive_attr": sensitive_attr,
            "constraint": constraint,
            "dropped_groups": dropped_groups,
        }

    train_mask = train_sensitive.isin(viable_groups)
    train = train.loc[train_mask].reset_index(drop=True)
    train_sensitive = train_sensitive.loc[train_mask].reset_index(drop=True)
    test_mask = test_sensitive.isin(viable_groups)
    test = test.loc[test_mask].reset_index(drop=True)
    test_sensitive = test_sensitive.loc[test_mask].reset_index(drop=True)
    if test.empty or test_sensitive.nunique() < 2:
        return {
            "status": "insufficient_groups",
            "sensitive_attr": sensitive_attr,
            "constraint": constraint,
            "dropped_groups": dropped_groups,
        }

    optimizer = ThresholdOptimizer(
        estimator=_PrefitThresholdEstimator(model),
        constraints=constraint,
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
    )
    optimizer.fit(
        train[feature_cols],
        train["y_true"].astype(int),
        sensitive_features=train_sensitive,
    )

    test_X = test[feature_cols] if set(feature_cols).issubset(test.columns) else None
    if test_X is None:
        baseline_pred = (test["y_prob"] >= 0.5).astype(int)
        mitigated_pred = baseline_pred
        thresholds = pd.DataFrame()
    else:
        baseline_pred = (test["y_prob"] >= 0.5).astype(int)
        mitigated_pred = pd.Series(
            optimizer.predict(test_X, sensitive_features=test_sensitive),
            index=test.index,
        ).astype(int)
        interp = optimizer.interpolated_thresholder_.interpolation_dict
        thresholds = pd.DataFrame(
            [
                {
                    "group": group,
                    "p0": entry.get("p0"),
                    "operation0": str(entry.get("operation0")),
                    "p1": entry.get("p1"),
                    "operation1": str(entry.get("operation1")),
                }
                for group, entry in interp.items()
            ]
        ).sort_values("group")

    baseline_metrics = _per_group_threshold_metrics(
        test["y_true"].astype(int), baseline_pred, test_sensitive
    )
    mitigated_metrics = _per_group_threshold_metrics(
        test["y_true"].astype(int), mitigated_pred, test_sensitive
    )

    thresholds.to_csv(artifacts / "fairness_thresholds.csv", index=False)
    baseline_metrics.to_csv(artifacts / "fairness_baseline_per_group.csv", index=False)
    mitigated_metrics.to_csv(artifacts / "fairness_mitigated_per_group.csv", index=False)

    summary = {
        "status": "ok",
        "sensitive_attr": sensitive_attr,
        "constraint": constraint,
        "objective": "balanced_accuracy_score",
        "viable_groups": list(viable_groups),
        "dropped_groups": dropped_groups,
        "selection_rate_gap_baseline": float(
            baseline_metrics["selection_rate"].max() - baseline_metrics["selection_rate"].min()
        ),
        "selection_rate_gap_mitigated": float(
            mitigated_metrics["selection_rate"].max() - mitigated_metrics["selection_rate"].min()
        ),
    }
    (artifacts / "fairness_mitigation_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def audit(
    cohort_path: str,
    test_predictions_path: str,
    artifacts_dir: str,
    threshold: float = 0.5,
) -> dict:
    cohort = pd.read_parquet(cohort_path)
    preds = pd.read_parquet(test_predictions_path)
    df = _prepare_audit_frame(cohort, preds)
    per_group = _per_group_metrics(df, threshold)
    gap_summary = _gap_summary(per_group)
    eod = _equalized_odds(df, threshold)

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    per_group.to_csv(artifacts / "fairness_per_group.csv", index=False)
    gap_summary.to_csv(artifacts / "fairness_gap_summary.csv", index=False)
    eod.to_csv(artifacts / "fairness_equalized_odds.csv", index=False)
    aequitas_status = _aequitas_report(df, artifacts)
    recommendations = _write_recommendations(gap_summary, eod, artifacts / "fairness_recommendations.md")

    summary = {
        "rows": int(len(df)),
        "threshold": float(threshold),
        "attributes": SENSITIVE_ATTRS,
        "aequitas_status": aequitas_status,
        "max_equalized_odds_difference": None
        if eod.empty
        else float(eod["equalized_odds_difference"].max(skipna=True)),
        "recommendations": recommendations,
    }
    (artifacts / "fairness_summary.json").write_text(json.dumps(summary, indent=2))

    figs = artifacts / "figures"
    figs.mkdir(exist_ok=True)
    for attr in ["sex", "race", "age_band", "insurance_type"]:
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
    _plot_gap_summary(gap_summary, figs)

    return {
        "per_group": per_group,
        "gap_summary": gap_summary,
        "equalized_odds_difference": eod,
        "aequitas_status": aequitas_status,
        "recommendations": recommendations,
    }


def mitigate_main() -> None:
    parser = argparse.ArgumentParser(description="Run Fairlearn ThresholdOptimizer post-processing.")
    parser.add_argument("--model", default="artifacts/model/model.joblib")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--train-features", default="artifacts/model/training_reference.parquet")
    parser.add_argument("--test-predictions", default="artifacts/test_predictions.parquet")
    parser.add_argument("--artifacts", default="artifacts/fairness")
    parser.add_argument("--sensitive-attr", default="race")
    parser.add_argument("--constraint", default="equalized_odds")
    args = parser.parse_args()

    summary = mitigate_thresholds(
        model_path=args.model,
        cohort_path=args.cohort,
        train_features_path=args.train_features,
        test_predictions_path=args.test_predictions,
        artifacts_dir=args.artifacts,
        sensitive_attr=args.sensitive_attr,
        constraint=args.constraint,
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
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
    if result["equalized_odds_difference"].empty:
        print("  no comparable subgroup attributes")
    else:
        print(result["equalized_odds_difference"].to_string(index=False))
    print(f"\nAequitas: {result['aequitas_status']}")
    print("\nRecommendations:")
    for line in result["recommendations"]:
        print(f"  - {line}")


if __name__ == "__main__":
    main()
