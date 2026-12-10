"""Evaluation metrics (all on open days)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def _clean(x: float) -> float | None:
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


def compute_metrics(actual_sales, predicted_sales) -> dict[str, float | None]:
    """RMSE on logSales (notebook metric) plus MAE, RMSE, WAPE, R2 on the Sales scale."""
    y = np.asarray(actual_sales, dtype=float)
    p = np.clip(np.asarray(predicted_sales, dtype=float), 0, None)
    if len(y) == 0:
        return {k: None for k in ("rmse_log", "mae", "rmse", "wape", "r2")}
    denom = np.abs(y).sum()
    return {
        "rmse_log": _clean(root_mean_squared_error(np.log1p(y), np.log1p(p))),
        "mae": _clean(mean_absolute_error(y, p)),
        "rmse": _clean(root_mean_squared_error(y, p)),
        "wape": _clean(np.abs(y - p).sum() / denom) if denom > 0 else None,
        "r2": _clean(r2_score(y, p)) if len(y) > 1 else None,
    }
