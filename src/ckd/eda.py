"""Exploratory data analysis artifacts for the CKD feature set."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NON_NUMERIC_COLS = {"id", "index_date", "gender", "race", "ethnicity"}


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


def _missingness(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        rows.append(
            {
                "feature": column,
                "dtype": str(df[column].dtype),
                "missing_count": int(df[column].isna().sum()),
                "missing_rate": float(df[column].isna().mean()),
                "n_unique": int(df[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_rate", "feature"], ascending=[False, True])


def _dataset_summary(df: pd.DataFrame, missingness: pd.DataFrame) -> dict:
    index_dates = pd.to_datetime(df["index_date"], errors="coerce") if "index_date" in df.columns else pd.Series(dtype="datetime64[ns]")
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "positive_rate": float(df["progressed"].mean()) if "progressed" in df.columns else None,
        "positive_count": int(df["progressed"].sum()) if "progressed" in df.columns else None,
        "numeric_columns": int(df.select_dtypes(include=[np.number]).shape[1]),
        "columns_with_missingness": int((missingness["missing_rate"] > 0).sum()),
        "max_missing_rate": float(missingness["missing_rate"].max()) if not missingness.empty else 0.0,
        "index_date_min": None if index_dates.empty else index_dates.min().isoformat(),
        "index_date_max": None if index_dates.empty else index_dates.max().isoformat(),
        "median_age": float(df["age"].median()) if "age" in df.columns else None,
    }


def _subgroup_progression(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "age" in work.columns:
        work["age_band"] = work["age"].map(_age_band)
    attrs = [attr for attr in ["gender", "race", "ethnicity", "age_band"] if attr in work.columns]
    rows = []
    for attr in attrs:
        for group, sub in work.groupby(attr, dropna=False):
            rows.append(
                {
                    "attribute": attr,
                    "group": "unknown" if pd.isna(group) else str(group),
                    "n": int(len(sub)),
                    "progression_rate": float(sub["progressed"].mean()),
                    "progressed": int(sub["progressed"].sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(["attribute", "group"])


def _numeric_correlations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col not in {"id"}]
    corr = df[numeric_cols].corr(numeric_only=True)
    target_corr = pd.DataFrame(columns=["feature", "correlation_with_progressed"])
    if "progressed" in corr.columns:
        target_corr = (
            corr["progressed"]
            .drop(labels=["progressed"], errors="ignore")
            .rename("correlation_with_progressed")
            .reset_index()
            .rename(columns={"index": "feature"})
        )
        target_corr["abs_correlation"] = target_corr["correlation_with_progressed"].abs()
        target_corr = target_corr.sort_values("abs_correlation", ascending=False).drop(columns="abs_correlation")
    return corr, target_corr


def _temporal_availability(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["index_date"] = pd.to_datetime(work["index_date"], errors="coerce")
    work = work.dropna(subset=["index_date"])
    value_cols = [
        col for col in work.columns if col not in NON_NUMERIC_COLS and col != "progressed"
    ]
    rows = []
    work["period"] = work["index_date"].dt.to_period("Q").astype(str)
    for period, sub in work.groupby("period"):
        row = {
            "period": period,
            "rows": int(len(sub)),
            "progression_rate": float(sub["progressed"].mean()),
            "overall_missing_rate": float(sub[value_cols].isna().mean().mean()) if value_cols else 0.0,
        }
        for feature in ["lab_egfr", "lab_creatinine", "lab_hba1c", "lab_sbp", "lab_bmi"]:
            if feature in sub.columns:
                row[f"{feature}_availability"] = float(1.0 - sub[feature].isna().mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("period")


def _plot_missingness(missingness: pd.DataFrame, figs_dir: Path, top_n: int = 15) -> None:
    sub = missingness.head(top_n).iloc[::-1]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sub["feature"], sub["missing_rate"])
    ax.set_xlabel("Missing rate")
    ax.set_title(f"Top {len(sub)} missing features")
    fig.tight_layout()
    fig.savefig(figs_dir / "missingness.png", dpi=120)
    plt.close(fig)


def _plot_subgroup_progression(subgroups: pd.DataFrame, figs_dir: Path) -> None:
    for attr, sub in subgroups.groupby("attribute"):
        fig, ax = plt.subplots(figsize=(8, 4))
        ordered = sub.sort_values("group")
        ax.bar(ordered["group"], ordered["progression_rate"])
        ax.set_ylabel("Progression rate")
        ax.set_title(f"Progression rate by {attr}")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(figs_dir / f"progression_{attr}.png", dpi=120)
        plt.close(fig)


def _plot_temporal_availability(temporal: pd.DataFrame, figs_dir: Path) -> None:
    if temporal.empty:
        return
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(temporal["period"], temporal["rows"], marker="o", label="rows")
    ax1.set_ylabel("Rows")
    ax1.tick_params(axis="x", rotation=35)

    ax2 = ax1.twinx()
    ax2.plot(temporal["period"], temporal["overall_missing_rate"], color="tab:red", marker="s", label="missing")
    ax2.set_ylabel("Overall missing rate")
    ax1.set_title("Temporal cohort volume and feature availability")

    fig.tight_layout()
    fig.savefig(figs_dir / "temporal_availability.png", dpi=120)
    plt.close(fig)


def _plot_correlation_heatmap(corr: pd.DataFrame, figs_dir: Path, top_features: list[str]) -> None:
    if corr.empty or not top_features:
        return
    sub = corr.loc[top_features, top_features]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(sub.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(top_features)))
    ax.set_xticklabels(top_features, rotation=45, ha="right")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features)
    ax.set_title("Correlation heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figs_dir / "correlation_heatmap.png", dpi=120)
    plt.close(fig)


def run_eda(features_path: str, artifacts_dir: str) -> dict:
    df = pd.read_parquet(features_path)
    artifacts = Path(artifacts_dir)
    figs_dir = artifacts / "figures"
    artifacts.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(exist_ok=True)

    missingness = _missingness(df)
    summary = _dataset_summary(df, missingness)
    subgroups = _subgroup_progression(df)
    corr, target_corr = _numeric_correlations(df)
    temporal = _temporal_availability(df)

    missingness.to_csv(artifacts / "missingness.csv", index=False)
    subgroups.to_csv(artifacts / "subgroup_progression.csv", index=False)
    corr.to_csv(artifacts / "correlation_matrix.csv")
    target_corr.to_csv(artifacts / "target_correlations.csv", index=False)
    temporal.to_csv(artifacts / "temporal_availability.csv", index=False)
    (artifacts / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    _plot_missingness(missingness, figs_dir)
    _plot_subgroup_progression(subgroups, figs_dir)
    _plot_temporal_availability(temporal, figs_dir)
    heatmap_features = target_corr["feature"].head(12).tolist()
    if "progressed" in corr.columns:
        heatmap_features = ["progressed", *heatmap_features]
    _plot_correlation_heatmap(corr, figs_dir, heatmap_features[:12])

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--artifacts", default="artifacts/eda")
    args = parser.parse_args()

    summary = run_eda(args.features, args.artifacts)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
