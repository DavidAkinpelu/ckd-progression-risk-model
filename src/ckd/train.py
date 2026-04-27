"""Train calibrated HistGradientBoosting model with MLflow logging."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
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
from sklearn.model_selection import TimeSeriesSplit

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
    X.index = df["id"].values if "id" in df.columns else X.index
    X.index.name = "id"
    return X, y


def _safe_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _safe_ap(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def _temporal_order(df: pd.DataFrame) -> pd.DataFrame:
    if "index_date" not in df.columns:
        raise ValueError("features must include index_date for temporal validation")
    ordered = df.copy()
    ordered["index_date"] = pd.to_datetime(ordered["index_date"], errors="coerce")
    if ordered["index_date"].isna().any():
        raise ValueError("index_date contains invalid timestamps")
    sort_cols = ["index_date"]
    if "id" in ordered.columns:
        sort_cols.append("id")
    return ordered.sort_values(sort_cols).reset_index(drop=True)


def _split_boundaries(n_rows: int, train_frac: float = 0.6, val_frac: float = 0.2) -> tuple[int, int]:
    if n_rows < 5:
        raise ValueError("need at least 5 rows for temporal train/val/test splits")
    train_end = int(n_rows * train_frac)
    val_end = int(n_rows * (train_frac + val_frac))
    train_end = min(max(train_end, 1), n_rows - 2)
    val_end = min(max(val_end, train_end + 1), n_rows - 1)
    return train_end, val_end


def _build_model(y_train: pd.Series) -> tuple[object, dict]:
    pos = y_train.sum()
    neg = (y_train == 0).sum()
    pos_weight = neg / pos if pos > 0 else 1.0
    use_early_stopping = len(y_train) >= 20

    base = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=10,
        l2_regularization=1.0,
        early_stopping=use_early_stopping,
        validation_fraction=0.15,
        class_weight={0: 1.0, 1: float(pos_weight)},
        random_state=RANDOM_STATE,
    )

    min_class_count = int(y_train.value_counts().min()) if y_train.nunique() >= 2 else 0
    if min_class_count >= 2:
        calibration_cv = min(5, min_class_count)
        model = CalibratedClassifierCV(base, method="isotonic", cv=calibration_cv)
        meta = {
            "calibration_method": "isotonic",
            "calibration_cv": int(calibration_cv),
            "pos_weight": float(pos_weight),
            "early_stopping": use_early_stopping,
        }
        return model, meta

    meta = {
        "calibration_method": "none",
        "calibration_cv": 0,
        "pos_weight": float(pos_weight),
        "early_stopping": use_early_stopping,
    }
    return base, meta


def _fit_model(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[object, dict]:
    model, meta = _build_model(y_train)
    model.fit(X_train, y_train)
    return model, meta


def _prediction_metrics(y_true: pd.Series, y_prob: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_auc": _safe_auc(y_true, y_prob),
        f"{prefix}_ap": _safe_ap(y_true, y_prob),
        f"{prefix}_brier": float(brier_score_loss(y_true, y_prob)),
    }


def _temporal_cv(
    X: pd.DataFrame,
    y: pd.Series,
    index_dates: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    max_splits = min(n_splits, len(X) - 1)
    if max_splits < 2:
        return pd.DataFrame()

    splitter = TimeSeriesSplit(n_splits=max_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X), start=1):
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]
        if y_train_fold.nunique() < 2:
            continue
        model, meta = _fit_model(X.iloc[train_idx], y_train_fold)
        val_prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "train_start": index_dates.iloc[train_idx[0]].isoformat(),
                "train_end": index_dates.iloc[train_idx[-1]].isoformat(),
                "val_start": index_dates.iloc[val_idx[0]].isoformat(),
                "val_end": index_dates.iloc[val_idx[-1]].isoformat(),
                "calibration_method": meta["calibration_method"],
                "calibration_cv": meta["calibration_cv"],
                **_prediction_metrics(y_val_fold, val_prob, "val"),
            }
        )
    return pd.DataFrame(rows)


def _temporal_split_summary(index_dates: pd.Series, train_end: int, val_end: int) -> dict:
    return {
        "train_start": index_dates.iloc[0].isoformat(),
        "train_end": index_dates.iloc[train_end - 1].isoformat(),
        "val_start": index_dates.iloc[train_end].isoformat(),
        "val_end": index_dates.iloc[val_end - 1].isoformat(),
        "test_start": index_dates.iloc[val_end].isoformat(),
        "test_end": index_dates.iloc[len(index_dates) - 1].isoformat(),
    }


def _plot_roc(y_true: np.ndarray, y_prob: np.ndarray, auc: float, out: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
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
    if len(np.unique(y_true)) < 2:
        return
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


def _decision_curve(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    thresholds = np.linspace(0.05, 0.95, 19)
    prevalence = float(np.mean(y_true))
    rows = []
    n = len(y_true)
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        odds = threshold / (1.0 - threshold)
        treat_all = prevalence - (1.0 - prevalence) * odds
        model_nb = (tp / n) - (fp / n) * odds
        rows.append(
            {
                "threshold": float(threshold),
                "model_net_benefit": float(model_nb),
                "treat_all_net_benefit": float(treat_all),
                "treat_none_net_benefit": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _plot_decision_curve(decision_curve: pd.DataFrame, out: Path) -> None:
    if decision_curve.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(decision_curve["threshold"], decision_curve["model_net_benefit"], label="Model")
    ax.plot(decision_curve["threshold"], decision_curve["treat_all_net_benefit"], label="Treat all")
    ax.plot(decision_curve["threshold"], decision_curve["treat_none_net_benefit"], label="Treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _mlflow_metrics(metrics: dict) -> dict[str, float]:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            out[key] = float(value)
    return out


def train(features_path: str, artifacts_dir: str, mlflow_experiment: str = "ckd-progression") -> dict:
    df = _temporal_order(pd.read_parquet(features_path))
    index_dates = df["index_date"].reset_index(drop=True)
    X, y = _split_features(df)
    train_end, val_end = _split_boundaries(len(df))

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    X_test = X.iloc[val_end:]
    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:val_end]
    y_test = y.iloc[val_end:]
    X_trainval = X.iloc[:val_end]
    y_trainval = y.iloc[:val_end]

    dev_model, dev_meta = _fit_model(X_train, y_train)
    val_prob = dev_model.predict_proba(X_val)[:, 1]

    model, model_meta = _fit_model(X_trainval, y_trainval)
    test_prob = model.predict_proba(X_test)[:, 1]
    temporal_cv = _temporal_cv(X_trainval, y_trainval, index_dates.iloc[:val_end])
    decision_curve = _decision_curve(y_test.to_numpy(), test_prob)

    metrics = {
        **_prediction_metrics(y_val, val_prob, "val"),
        **_prediction_metrics(y_test, test_prob, "test"),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "n_features": int(X.shape[1]),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_val": float(y_val.mean()),
        "positive_rate_test": float(y_test.mean()),
        "split_strategy": "temporal",
        "calibration_method_dev": dev_meta["calibration_method"],
        "calibration_cv_dev": dev_meta["calibration_cv"],
        "calibration_method_prod": model_meta["calibration_method"],
        "calibration_cv_prod": model_meta["calibration_cv"],
        "early_stopping_dev": int(dev_meta["early_stopping"]),
        "early_stopping_prod": int(model_meta["early_stopping"]),
        "pos_weight_dev": dev_meta["pos_weight"],
        "pos_weight_prod": model_meta["pos_weight"],
        "decision_curve_max_net_benefit": float(decision_curve["model_net_benefit"].max()),
    }
    if not temporal_cv.empty:
        metrics["temporal_cv_auc_mean"] = float(temporal_cv["val_auc"].dropna().mean())
        metrics["temporal_cv_auc_std"] = float(temporal_cv["val_auc"].dropna().std(ddof=0))
        metrics["temporal_cv_ap_mean"] = float(temporal_cv["val_ap"].dropna().mean())
        metrics["temporal_cv_ap_std"] = float(temporal_cv["val_ap"].dropna().std(ddof=0))
        metrics["temporal_cv_brier_mean"] = float(temporal_cv["val_brier"].dropna().mean())
        metrics["temporal_cv_brier_std"] = float(temporal_cv["val_brier"].dropna().std(ddof=0))

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "figures").mkdir(exist_ok=True)
    _plot_roc(y_test.to_numpy(), test_prob, metrics["test_auc"], artifacts / "figures" / "roc.png")
    _plot_calibration(y_test.to_numpy(), test_prob, artifacts / "figures" / "calibration.png")
    decision_curve.to_csv(artifacts / "decision_curve.csv", index=False)
    _plot_decision_curve(decision_curve, artifacts / "figures" / "decision_curve.png")
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (artifacts / "split_summary.json").write_text(
        json.dumps(_temporal_split_summary(index_dates, train_end, val_end), indent=2)
    )
    if not temporal_cv.empty:
        temporal_cv.to_csv(artifacts / "temporal_cv_metrics.csv", index=False)

    test_out = X_test.copy()
    test_out["y_true"] = y_test.to_numpy()
    test_out["y_prob"] = test_prob
    test_out["index_date"] = index_dates.iloc[val_end:].to_numpy()
    test_out.reset_index().to_parquet(artifacts / "test_predictions.parquet", index=False)
    val_out = X_val.copy()
    val_out["y_true"] = y_val.to_numpy()
    val_out["y_prob"] = val_prob
    val_out["index_date"] = index_dates.iloc[train_end:val_end].to_numpy()
    val_out.reset_index().to_parquet(artifacts / "val_predictions.parquet", index=False)

    model_dir = artifacts / "model"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "feature_names.json").write_text(json.dumps(list(X.columns)))
    train_out = X_trainval.copy()
    train_out["y_true"] = y_trainval.to_numpy()
    train_out["index_date"] = index_dates.iloc[:val_end].to_numpy()
    train_out.reset_index().to_parquet(model_dir / "training_reference.parquet", index=False)

    mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run():
        mlflow.log_params({
            "max_iter": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_samples_leaf": 10,
            "split_strategy": "temporal",
            "calibration_method_dev": dev_meta["calibration_method"],
            "calibration_cv_dev": dev_meta["calibration_cv"],
            "calibration_method_prod": model_meta["calibration_method"],
            "calibration_cv_prod": model_meta["calibration_cv"],
            "early_stopping_dev": dev_meta["early_stopping"],
            "early_stopping_prod": model_meta["early_stopping"],
            "pos_weight_dev": dev_meta["pos_weight"],
            "pos_weight_prod": model_meta["pos_weight"],
        })
        mlflow.log_metrics(_mlflow_metrics(metrics))
        mlflow.log_artifacts(str(artifacts), artifact_path="model_artifacts")
        mlflow.sklearn.log_model(model, name="ckd_risk_model")

    return metrics


def main() -> None:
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
