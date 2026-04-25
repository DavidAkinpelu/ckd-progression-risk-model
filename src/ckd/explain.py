"""SHAP explainability for the CKD risk model.

Uses an uncalibrated HistGradientBoosting model fit on the same features for
TreeExplainer compatibility. The calibrated model only changes the score
mapping, not feature attribution ordering, so this is sound for interpretation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ckd.train import NON_FEATURE_COLS, RANDOM_STATE, _split_features


def explain(features_path: str, artifacts_dir: str, top_n: int = 20) -> pd.DataFrame:
    df = pd.read_parquet(features_path)
    X, y = _split_features(df)
    X = X.astype("float64")  # SHAP TreeExplainer rejects pandas nullable dtypes

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    pos = y_train.sum()
    neg = (y_train == 0).sum()
    pos_weight = neg / pos if pos > 0 else 1.0

    model = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=10,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        class_weight={0: 1.0, 1: float(pos_weight)},
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    explainer = shap.Explainer(model)
    shap_values = explainer(X_test)

    if shap_values.values.ndim == 3:
        sv = shap_values.values[..., 1]
        base = shap_values.base_values[..., 1] if shap_values.base_values.ndim > 1 else shap_values.base_values
    else:
        sv = shap_values.values
        base = shap_values.base_values

    importance = pd.DataFrame(
        {"feature": X_test.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)

    artifacts = Path(artifacts_dir)
    figs = artifacts / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    plt.figure()
    shap.summary_plot(sv, X_test, max_display=top_n, show=False)
    plt.tight_layout()
    plt.savefig(figs / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(sv, X_test, plot_type="bar", max_display=top_n, show=False)
    plt.tight_layout()
    plt.savefig(figs / "shap_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    importance.to_csv(artifacts / "shap_importance.csv", index=False)

    return importance


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()

    imp = explain(args.features, args.artifacts)
    print("Top 15 features by mean |SHAP|:")
    print(imp.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
