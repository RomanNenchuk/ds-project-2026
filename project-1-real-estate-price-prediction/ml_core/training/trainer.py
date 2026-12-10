"""
Model factory + full training orchestration:
- builds a Pipeline(preprocessor, model)
- runs the chosen validation strategy for an honest performance estimate
- re-fits the final pipeline on the FULL dataset (this is what gets saved)
- computes feature importances
- packages everything into a single artifact for joblib persistence

Supports RandomForest out of the box; XGBoost / LightGBM are optional and
only required if the user picks them (import is lazy so the app still runs
without those packages installed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ml_core.config import TARGET_COLUMN
from ml_core.preprocessing.pipeline import build_preprocessor, get_output_feature_names
from ml_core.training.cv import ValidationConfig, ValidationResult, evaluate_with_strategy
from ml_core.training.metrics import compute_regression_metrics

ModelType = Literal["random_forest", "xgboost", "lightgbm"]

DEFAULT_RF_PARAMS = dict(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)

DEFAULT_XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1,
)

DEFAULT_LGBM_PARAMS = dict(
    n_estimators=300,
    max_depth=-1,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
)


def get_default_params(model_type: ModelType) -> dict[str, Any]:
    return {
        "random_forest": DEFAULT_RF_PARAMS,
        "xgboost": DEFAULT_XGB_PARAMS,
        "lightgbm": DEFAULT_LGBM_PARAMS,
    }[model_type].copy()


def build_model(model_type: ModelType, params: dict[str, Any]):
    """
    Instantiate the regressor. XGBoost/LightGBM are imported lazily so the
    rest of the app works even if those optional dependencies are missing —
    the UI should catch ImportError and tell the user to `pip install` them.
    """
    if model_type == "random_forest":
        return RandomForestRegressor(**params)

    elif model_type == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise ImportError(
                "xgboost is not installed. Run `pip install xgboost` to use this model."
            ) from e
        return XGBRegressor(**params)

    elif model_type == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:
            raise ImportError(
                "lightgbm is not installed. Run `pip install lightgbm` to use this model."
            ) from e
        return LGBMRegressor(**params)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


@dataclass
class TrainingArtifact:
    """
    Everything needed to persist a trained model and later use it for
    prediction/analytics without re-training.
    """
    pipeline: Pipeline
    model_type: ModelType
    model_params: dict[str, Any]
    selected_features: list[str]
    validation_config: ValidationConfig
    validation_metrics: dict[str, float]
    fold_metrics: list[dict[str, float]]
    y_true_oof: np.ndarray
    y_pred_oof: np.ndarray
    feature_importances: dict[str, float]  # post-OHE feature name -> importance
    trained_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    n_train_rows: int = 0


def train_model(
    df: pd.DataFrame,
    selected_features: list[str],
    model_type: ModelType,
    model_params: dict[str, Any],
    validation_config: ValidationConfig,
    target_column: str = TARGET_COLUMN,
) -> TrainingArtifact:
    """
    Full training entrypoint called when the user presses "Train Model".

    1. Split X/y from the dataframe using only `selected_features`.
    2. Build preprocessing + model Pipeline.
    3. Evaluate honestly via the chosen validation strategy (holdout or k-fold).
    4. Re-fit the pipeline on the FULL dataset (final model to persist).
    5. Extract feature importances from the final fitted model.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe.")
    if not selected_features:
        raise ValueError("At least one feature must be selected for training.")

    X = df[selected_features].copy()
    y = df[target_column].copy()

    preprocessor = build_preprocessor(selected_features)
    model = build_model(model_type, model_params)
    pipeline_template = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # Step 1: honest performance estimate via chosen validation strategy
    val_result: ValidationResult = evaluate_with_strategy(pipeline_template, X, y, validation_config)

    # Step 2: refit on the FULL dataset — this is the pipeline that gets saved
    final_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(selected_features)),
        ("model", build_model(model_type, model_params)),
    ])
    final_pipeline.fit(X, y)

    # Step 3: feature importances (RandomForest / XGBoost / LightGBM all expose
    # feature_importances_ after fitting via the sklearn-compatible API)
    feature_importances = {}
    fitted_model = final_pipeline.named_steps["model"]
    if hasattr(fitted_model, "feature_importances_"):
        output_names = get_output_feature_names(final_pipeline.named_steps["preprocessor"])
        importances = fitted_model.feature_importances_
        feature_importances = dict(zip(output_names, importances.tolist()))
        # sort descending for convenience downstream
        feature_importances = dict(
            sorted(feature_importances.items(), key=lambda kv: kv[1], reverse=True)
        )

    artifact = TrainingArtifact(
        pipeline=final_pipeline,
        model_type=model_type,
        model_params=model_params,
        selected_features=selected_features,
        validation_config=validation_config,
        validation_metrics=val_result.metrics,
        fold_metrics=val_result.fold_metrics,
        y_true_oof=val_result.y_true_oof,
        y_pred_oof=val_result.y_pred_oof,
        feature_importances=feature_importances,
        n_train_rows=len(df),
    )
    return artifact


def save_artifact(artifact: TrainingArtifact, path: str) -> None:
    """Persist a TrainingArtifact to disk with joblib."""
    import joblib
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: str) -> TrainingArtifact:
    """Load a previously saved TrainingArtifact."""
    import joblib
    return joblib.load(path)
