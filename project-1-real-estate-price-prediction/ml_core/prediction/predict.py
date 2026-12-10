"""
Prediction utilities for single-property and batch prediction.
Operates on an already-trained TrainingArtifact (loaded from joblib or
freshly trained in-session) — never retrains anything.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

from ml_core.training.trainer import TrainingArtifact
from ml_core.training.metrics import compute_regression_metrics, compute_residuals
from ml_core.config import TARGET_COLUMN


def predict_single(artifact: TrainingArtifact, feature_values: dict[str, Any]) -> float:
    """
    Predict the price for a single property given a dict of feature_name -> value.
    Missing features (not in feature_values) are left as NaN and handled by
    the pipeline's imputers, exactly like at training time.
    """
    row = {feat: feature_values.get(feat, np.nan) for feat in artifact.selected_features}
    df_row = pd.DataFrame([row])
    prediction = artifact.pipeline.predict(df_row)
    return float(prediction[0])


def predict_batch(artifact: TrainingArtifact, df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict prices for a batch of properties provided as a dataframe (e.g.
    uploaded CSV). Only the columns the model was trained on are used;
    missing required columns raise a clear error before hitting sklearn's
    less friendly error message.

    Returns a copy of the input dataframe with an added `predicted_price`
    column (and `actual_price` / error columns if the true price was present
    in the uploaded file, e.g. for validation-style batch uploads).
    """
    missing_cols = [f for f in artifact.selected_features if f not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded file is missing required columns for this model: {missing_cols}"
        )

    X = df[artifact.selected_features].copy()
    predictions = artifact.pipeline.predict(X)

    result = df.copy()
    result["predicted_price"] = predictions

    if TARGET_COLUMN in df.columns:
        result["actual_price"] = df[TARGET_COLUMN]
        result["error"] = result["actual_price"] - result["predicted_price"]
        result["abs_error"] = result["error"].abs()
        result["pct_error"] = (result["error"] / result["actual_price"].replace(0, np.nan)) * 100

    return result


def batch_predictions_to_csv_bytes(result_df: pd.DataFrame) -> bytes:
    """Serialize a batch-prediction result dataframe to CSV bytes for download."""
    buffer = io.StringIO()
    result_df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def evaluate_on_labeled_data(artifact: TrainingArtifact, df: pd.DataFrame,
                               target_column: str = TARGET_COLUMN) -> dict[str, Any]:
    """
    For "Actual vs Predicted" analytics on an arbitrary labeled dataframe
    (e.g. the full dataset, or a held-out file the user uploads with true
    prices included). Returns metrics + residuals + the raw arrays so the
    UI can plot Actual vs Predicted and residual charts.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found for evaluation.")

    X = df[artifact.selected_features].copy()
    y_true = df[target_column].values
    y_pred = artifact.pipeline.predict(X)

    metrics = compute_regression_metrics(y_true, y_pred)
    residuals = compute_residuals(y_true, y_pred)

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        **residuals,
    }
