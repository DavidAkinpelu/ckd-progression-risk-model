"""Train calibrated HistGradientBoosting model with MLflow logging."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NON_FEATURE_COLS = {"id", "gender", "race", "ethnicity", "index_date", "progressed"}
RANDOM_STATE = 42


def _split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = df["progressed"].astype(int)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].copy()
    for c in X.columns:
        if X[c].dtype == "bool":
            X[c] = X[c].astype(int)
        elif X[c].dtype == "object":
            X[c] = pd.to_numeric(X[c], errors="coerce")
    # Preserve id alongside features (consumers join back to the cohort by id)
    X.index = df["id"].values if "id" in df.columns else X.index
    X.index.name = "id"
    return X, y


def _plot_roc(y_true: np.ndarray, y_prob: np.ndarray, auc: float, out: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_calibration(y_true: np.ndarray, y_prob: np.ndarray, out: Path) -> None:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_pred, frac_pos, "o-", label="Model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction positive")
    ax.set_title("Calibration (reliability) curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def train(features_path: str, artifacts_dir: str, mlflow_experiment: str = "ckd-progression") -> dict:
    df = pd.read_parquet(features_path)
    X, y = _split_features(df)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=RANDOM_STATE
    )

    pos = y_train.sum()
    neg = (y_train == 0).sum()
    pos_weight = neg / pos if pos > 0 else 1.0

    base = HistGradientBoostingClassifier(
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

    n_calib_splits = max(2, min(5, int(min(y_train.value_counts()))))
    model = CalibratedClassifierCV(base, method="isotonic", cv=n_calib_splits)
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "val_auc": float(roc_auc_score(y_val, val_prob)),
        "val_ap": float(average_precision_score(y_val, val_prob)),
        "val_brier": float(brier_score_loss(y_val, val_prob)),
        "test_auc": float(roc_auc_score(y_test, test_prob)),
        "test_ap": float(average_precision_score(y_test, test_prob)),
        "test_brier": float(brier_score_loss(y_test, test_prob)),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "n_features": int(X.shape[1]),
        "positive_rate_train": float(y_train.mean()),
    }

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "figures").mkdir(exist_ok=True)
    _plot_roc(y_test.to_numpy(), test_prob, metrics["test_auc"], artifacts / "figures" / "roc.png")
    _plot_calibration(y_test.to_numpy(), test_prob, artifacts / "figures" / "calibration.png")
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2))

    test_out = X_test.copy()
    test_out["y_true"] = y_test.to_numpy()
    test_out["y_prob"] = test_prob
    test_out.reset_index().to_parquet(artifacts / "test_predictions.parquet", index=False)

    mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run():
        mlflow.log_params({
            "max_iter": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_samples_leaf": 10,
            "calibration_method": "isotonic",
            "calibration_cv": n_calib_splits,
            "pos_weight": pos_weight,
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(artifacts), artifact_path="model_artifacts")
        mlflow.sklearn.log_model(model, name="ckd_risk_model")

    return metrics


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()

    metrics = train(args.features, args.artifacts)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:>22}: {v:.4f}")
        else:
            print(f"  {k:>22}: {v}")


if __name__ == "__main__":
    main()
