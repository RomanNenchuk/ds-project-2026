"""
Sensitivity analysis: vary ONE numerical feature across a range while
holding all other property characteristics fixed, and observe how the
predicted price responds. Useful for understanding model behavior
(e.g. "how much does an extra bedroom add, holding everything else equal").
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_core.training.trainer import TrainingArtifact
from ml_core.data_generation.schema import NUMERICAL_FEATURES, CATEGORICAL_FEATURES


def numerical_sensitivity(
    artifact: TrainingArtifact,
    base_values: dict[str, Any],
    varying_feature: str,
    n_points: int = 30,
    value_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """
    Vary `varying_feature` across `n_points` values (linspace) while keeping
    every other feature fixed at `base_values`, and return predicted prices.

    Parameters
    ----------
    base_values : dict
        A full set of feature_name -> value for ONE property (typically the
        values the user entered in the single-prediction form, or the
        dataset's median/mode row).
    varying_feature : str
        Must be one of the model's NUMERICAL selected_features.
    value_range : (min, max), optional
        If not given, defaults to +/- 40% around the base value (or a small
        absolute range if the base value is 0).

    Returns
    -------
    DataFrame with columns [varying_feature, "predicted_price"]
    """
    if varying_feature not in artifact.selected_features:
        raise ValueError(f"'{varying_feature}' is not one of the model's trained features.")
    if varying_feature not in NUMERICAL_FEATURES:
        raise ValueError(f"'{varying_feature}' is not numerical; use categorical_sensitivity instead.")

    base_val = base_values.get(varying_feature, 0)

    if value_range is None:
        if base_val == 0:
            lo, hi = 0, 10
        else:
            lo, hi = base_val * 0.6, base_val * 1.4
    else:
        lo, hi = value_range

    sweep_values = np.linspace(lo, hi, n_points)

    rows = []
    for v in sweep_values:
        row = dict(base_values)
        row[varying_feature] = v
        rows.append(row)

    df_sweep = pd.DataFrame(rows)[artifact.selected_features]
    predictions = artifact.pipeline.predict(df_sweep)

    return pd.DataFrame({
        varying_feature: sweep_values,
        "predicted_price": predictions,
    })


def categorical_sensitivity(
    artifact: TrainingArtifact,
    base_values: dict[str, Any],
    varying_feature: str,
    categories: list[str],
) -> pd.DataFrame:
    """
    Same idea as numerical_sensitivity but for a categorical feature:
    predict the price for each possible category value, holding everything
    else fixed. E.g. "how does predicted price change across all conditions
    (Poor..Excellent) for this exact house?"
    """
    if varying_feature not in artifact.selected_features:
        raise ValueError(f"'{varying_feature}' is not one of the model's trained features.")
    if varying_feature not in CATEGORICAL_FEATURES:
        raise ValueError(f"'{varying_feature}' is not categorical; use numerical_sensitivity instead.")

    rows = []
    for cat_value in categories:
        row = dict(base_values)
        row[varying_feature] = cat_value
        rows.append(row)

    df_sweep = pd.DataFrame(rows)[artifact.selected_features]
    predictions = artifact.pipeline.predict(df_sweep)

    return pd.DataFrame({
        varying_feature: categories,
        "predicted_price": predictions,
    })
