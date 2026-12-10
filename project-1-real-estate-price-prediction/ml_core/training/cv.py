"""
Validation strategy helpers: plain 80/20 holdout and k-fold cross-validation.
Both are exposed through a single `evaluate_with_strategy` entrypoint so the
trainer doesn't need to branch on validation type itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

from ml_core.training.metrics import compute_regression_metrics

ValidationMethod = Literal["holdout", "kfold"]


@dataclass
class ValidationConfig:
    method: ValidationMethod = "holdout"
    test_size: float = 0.2          # used when method == "holdout"
    n_splits: int = 5               # used when method == "kfold"
    random_state: int = 42
    shuffle: bool = True


@dataclass
class ValidationResult:
    method: ValidationMethod
    metrics: dict[str, float]              # averaged metrics (holdout: single run; kfold: mean across folds)
    fold_metrics: list[dict[str, float]]   # per-fold metrics (holdout: list of length 1)
    y_true_oof: np.ndarray                 # out-of-fold (or holdout) true values, for Actual vs Predicted plot
    y_pred_oof: np.ndarray                 # out-of-fold (or holdout) predictions


def evaluate_with_strategy(
    pipeline_template,
    X: pd.DataFrame,
    y: pd.Series,
    config: ValidationConfig,
) -> ValidationResult:
    """
    Fit and evaluate `pipeline_template` (an sklearn Pipeline, NOT yet fitted)
    according to the chosen validation strategy.

    For holdout: fits once on 80% (or 1-test_size), evaluates on the rest.
    For k-fold: fits k times, each fold held out once; metrics are averaged
    and out-of-fold predictions are concatenated to cover the whole dataset.

    Returns a ValidationResult with the FINAL fitted pipeline left untouched —
    the caller is responsible for fitting the pipeline on the FULL dataset
    afterwards for the model that actually gets saved/used for prediction.
    This function is purely for honest performance estimation.
    """
    if config.method == "holdout":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_state
        )
        model = clone(pipeline_template)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_regression_metrics(y_test.values, y_pred)

        return ValidationResult(
            method="holdout",
            metrics=metrics,
            fold_metrics=[metrics],
            y_true_oof=y_test.values,
            y_pred_oof=y_pred,
        )

    elif config.method == "kfold":
        kf = KFold(n_splits=config.n_splits, shuffle=config.shuffle, random_state=config.random_state)

        fold_metrics = []
        y_true_oof = np.zeros(len(y))
        y_pred_oof = np.zeros(len(y))
        y_array = y.values

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y_array[train_idx], y_array[val_idx]

            model = clone(pipeline_template)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            fold_metrics.append(compute_regression_metrics(y_val, y_pred))
            y_true_oof[val_idx] = y_val
            y_pred_oof[val_idx] = y_pred

        # Average metrics across folds (mean of each metric independently)
        avg_metrics = {
            key: round(float(np.mean([fm[key] for fm in fold_metrics])), 4)
            for key in fold_metrics[0].keys()
        }

        return ValidationResult(
            method="kfold",
            metrics=avg_metrics,
            fold_metrics=fold_metrics,
            y_true_oof=y_true_oof,
            y_pred_oof=y_pred_oof,
        )

    else:
        raise ValueError(f"Unknown validation method: {config.method}")
