"""
Regression metrics used across Training and Prediction/Analytics modes.
Kept as plain functions (not sklearn scorer objects) so they can be reused
identically in cross-validation, holdout evaluation, and analytics tables.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    MAPE as a percentage. Guards against division by zero (shouldn't happen
    with our price floor of 30000, but defensive anyway).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """
    Compute the full metrics set required by the spec: MAE, RMSE, R2, MAPE.
    Returns a plain dict so it's trivially JSON/joblib-serializable and easy
    to display in Streamlit (st.metric / st.dataframe).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(rmse, 2),
        "R2": round(float(r2), 4),
        "MAPE": round(mape, 2),
    }


def compute_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """
    Residual analytics helper: raw residuals, absolute residuals, and
    percentage residuals — used for the residual-analysis plots.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    abs_residuals = np.abs(residuals)
    mask = y_true != 0
    pct_residuals = np.full_like(y_true, np.nan, dtype=float)
    pct_residuals[mask] = (residuals[mask] / y_true[mask]) * 100

    return {
        "residuals": residuals,
        "abs_residuals": abs_residuals,
        "pct_residuals": pct_residuals,
    }
