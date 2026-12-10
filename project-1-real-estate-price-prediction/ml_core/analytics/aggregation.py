"""
Categorical aggregation analytics: group predictions by a categorical
feature (city, state, property_type, condition, ...) and report count,
mean/median actual & predicted price, and error statistics per group.
"""

from __future__ import annotations

import pandas as pd

from ml_core.training.trainer import TrainingArtifact
from ml_core.config import TARGET_COLUMN


def aggregate_by_category(
    artifact: TrainingArtifact,
    df: pd.DataFrame,
    group_by: str,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """
    Group `df` by `group_by` (e.g. "city", "state", "property_type",
    "condition") and compute, per group:
      - record count
      - mean/median actual price
      - mean/median predicted price
      - mean absolute error, mean percentage error

    `df` must contain both the model's selected_features and the true
    target column (typically the full generated dataset, since predictions
    are computed on the fly here).
    """
    if group_by not in df.columns:
        raise ValueError(f"Column '{group_by}' not found in dataframe.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe.")

    X = df[artifact.selected_features].copy()
    predictions = artifact.pipeline.predict(X)

    work_df = pd.DataFrame({
        group_by: df[group_by].values,
        "actual_price": df[target_column].values,
        "predicted_price": predictions,
    })
    work_df["abs_error"] = (work_df["actual_price"] - work_df["predicted_price"]).abs()
    work_df["pct_error"] = (work_df["abs_error"] / work_df["actual_price"].replace(0, pd.NA)) * 100

    agg = work_df.groupby(group_by).agg(
        record_count=("actual_price", "count"),
        mean_actual_price=("actual_price", "mean"),
        median_actual_price=("actual_price", "median"),
        mean_predicted_price=("predicted_price", "mean"),
        median_predicted_price=("predicted_price", "median"),
        mean_abs_error=("abs_error", "mean"),
        mean_pct_error=("pct_error", "mean"),
    ).reset_index()

    agg = agg.sort_values("record_count", ascending=False).reset_index(drop=True)

    # round for display
    numeric_cols = agg.select_dtypes(include="number").columns.difference(["record_count"])
    agg[numeric_cols] = agg[numeric_cols].round(2)

    return agg


AVAILABLE_AGGREGATION_COLUMNS = ["city", "state", "property_type", "condition", "season_listed"]
