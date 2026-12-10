"""ML logic of the microservice: dataset handling, training, inference, analytics.

Wraps the bundled ``ml_core`` package (ported from the original application: preprocessing,
training, metrics, sensitivity, aggregation) so that training and inference use
exactly the same code path as the original Streamlit app. The trained artifact
contains the fitted sklearn ``Pipeline(preprocessor, model)``, therefore
inference applies precisely the same transformations as training.
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from api import config
from api.schemas import TrainRequest

from ml_core.analytics.aggregation import AVAILABLE_AGGREGATION_COLUMNS, aggregate_by_category
from ml_core.analytics.pca import compute_pca
from ml_core.analytics.feature_importance import get_feature_importance_df, get_grouped_feature_importance_df
from ml_core.config import CITIES, TARGET_COLUMN
from ml_core.data_generation.schema import (
    ALL_FEATURE_NAMES, BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURE_SPECS, NUMERICAL_FEATURES,
)
from ml_core.prediction.predict import evaluate_on_labeled_data, predict_batch, predict_single
from ml_core.prediction.sensitivity import categorical_sensitivity, numerical_sensitivity
from ml_core.training.cv import ValidationConfig
from ml_core.training.trainer import TrainingArtifact, get_default_params, train_model

logger = logging.getLogger("ml_api.service")

MODEL_TYPES = ["random_forest", "xgboost", "lightgbm"]
# Extra hyperparameters (besides the defaults' keys) that clients may override.
_ALLOWED_EXTRA_PARAMS = {"min_samples_split", "min_samples_leaf", "max_features", "num_leaves",
                         "subsample", "colsample_bytree", "learning_rate"}
_LOCKED_PARAMS = {"random_state", "n_jobs"}   # fixed for reproducibility / safety
MIN_TRAIN_ROWS = 50


# ----------------------------------------------------------------- errors
class ServiceError(Exception):
    """Base class; ``status_code`` is mapped to the HTTP status by the API layer."""
    status_code = 500


class ValidationFailed(ServiceError):
    status_code = 422


class ModelNotReadyError(ServiceError):
    status_code = 409


class DatasetNotFoundError(ServiceError):
    status_code = 404


class TrainingBusyError(ServiceError):
    status_code = 409


class ModelDependencyError(ServiceError):
    status_code = 501


# ---------------------------------------------------------------- helpers
def _py(v: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-friendly python values (NaN -> None)."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if v is pd.NA:
        return None
    return v


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> list of JSON-safe dicts."""
    return [{k: _py(v) for k, v in row.items()} for row in df.to_dict("records")]


def category_options() -> dict[str, list[str]]:
    """Allowed values for categorical features, from the original schema."""
    opts = {s.name: list(s.values) for s in FEATURE_SPECS if s.kind == "categorical" and s.values}
    opts["state"] = sorted({c["state"] for c in CITIES.values()})
    return opts


class ModelService:
    """Owns the dataset and the active trained model. One instance lives in ``app.state``."""

    def __init__(self, data_path: Path, model_path: Path, random_state: int = 42) -> None:
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.random_state = random_state
        self._artifact: Optional[TrainingArtifact] = None
        self._train_lock = threading.Lock()
        self._df_cache: Optional[tuple[float, pd.DataFrame]] = None

    # ------------------------------------------------------------ model state
    @property
    def has_model(self) -> bool:
        return self._artifact is not None

    def load_model_from_disk(self) -> bool:
        """Load a previously persisted model, if any. Returns True on success."""
        if not self.model_path.exists():
            return False
        try:
            self._artifact = joblib.load(self.model_path)
            logger.info("Loaded model '%s' from %s", self._artifact.model_type, self.model_path)
            return True
        except Exception:  # corrupted / incompatible file must not crash startup
            logger.exception("Could not load model from %s", self.model_path)
            return False

    def _require_model(self) -> TrainingArtifact:
        if self._artifact is None:
            raise ModelNotReadyError("No trained model available. Call POST /train first.")
        return self._artifact

    # ---------------------------------------------------------------- dataset
    @property
    def dataset_available(self) -> bool:
        return self.data_path.exists()

    def generate_dataset(self, n: int = 20000, seed: int = 42) -> dict[str, Any]:
        """Generate synthetic data with the original generator and store it as the active dataset."""
        from ml_core.generate_data import generate_dataset
        df = generate_dataset(n, seed)
        self._write_dataset(df)
        logger.info("Generated synthetic dataset: %d rows (seed=%d)", n, seed)
        return self.data_summary()

    def save_uploaded_csv(self, content: bytes) -> dict[str, Any]:
        """Validate and store an uploaded CSV as the active dataset."""
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            raise ValidationFailed(f"Cannot parse CSV: {e}") from e
        missing = [c for c in [TARGET_COLUMN, *ALL_FEATURE_NAMES] if c not in df.columns]
        if missing:
            raise ValidationFailed(f"CSV is missing required columns: {missing}")
        if len(df) < MIN_TRAIN_ROWS:
            raise ValidationFailed(f"CSV must contain at least {MIN_TRAIN_ROWS} rows, got {len(df)}.")
        self._write_dataset(df)
        return self.data_summary()

    def _write_dataset(self, df: pd.DataFrame) -> None:
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.data_path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, self.data_path)
        self._df_cache = None

    def get_dataset(self, auto_generate: bool = True) -> pd.DataFrame:
        """Return the active dataset (cached by file mtime). Generates the default one on first use."""
        if not self.data_path.exists():
            if not auto_generate:
                raise DatasetNotFoundError("No dataset. Call POST /data/generate or POST /data/upload.")
            self.generate_dataset()
        mtime = self.data_path.stat().st_mtime
        if self._df_cache is None or self._df_cache[0] != mtime:
            self._df_cache = (mtime, pd.read_csv(self.data_path))
        return self._df_cache[1]

    def data_summary(self) -> dict[str, Any]:
        df = self.get_dataset()
        miss = df.isna().sum()
        return {
            "path": str(self.data_path), "rows": len(df), "columns": list(df.columns),
            "revision": str(self.data_path.stat().st_mtime_ns),   # changes whenever the dataset is replaced
            "missing": {k: int(v) for k, v in miss[miss > 0].items()},
            "price_stats": {k: _py(v) for k, v in df[TARGET_COLUMN].describe().items()},
        }

    def data_sample(self, n: int) -> list[dict[str, Any]]:
        df = self.get_dataset()
        if n >= len(df):
            return df_to_records(df)          # whole dataset, original row order
        return df_to_records(df.sample(n, random_state=self.random_state))

    # -------------------------------------------------------------- metadata
    def schema(self) -> dict[str, Any]:
        """Feature schema + defaults so clients never need to import the ML code."""
        opts = category_options()
        defaults: dict[str, Any] = {}
        if self.dataset_available:
            df = self.get_dataset()
            med, mode = df[ALL_FEATURE_NAMES].median(numeric_only=True), df[ALL_FEATURE_NAMES].mode().iloc[0]
            defaults = {f: _py(med[f]) if f in med.index else _py(mode[f]) for f in ALL_FEATURE_NAMES}
        return {
            "target": TARGET_COLUMN,
            "features": [{"name": s.name, "kind": s.kind, "description": s.description,
                          "values": opts.get(s.name), "default": defaults.get(s.name)} for s in FEATURE_SPECS],
            "default_training_features": [f for f in ALL_FEATURE_NAMES if f != "state"],
            "aggregation_columns": AVAILABLE_AGGREGATION_COLUMNS,
            "models": self.available_models(),
        }

    def available_models(self) -> list[dict[str, Any]]:
        out = []
        for mt in MODEL_TYPES:
            installed = True
            if mt != "random_forest":
                try:
                    __import__("xgboost" if mt == "xgboost" else "lightgbm")
                except ImportError:
                    installed = False
            out.append({"model_type": mt, "installed": installed, "default_params": get_default_params(mt)})
        return out

    def model_info(self) -> dict[str, Any]:
        if self._artifact is None:
            return {"model_available": False}
        a = self._artifact
        return {
            "model_available": True, "model_type": a.model_type, "params": a.model_params,
            "features": a.selected_features, "n_features": len(a.selected_features),
            "n_output_features": len(a.feature_importances), "trained_at": a.trained_at,
            "n_train_rows": a.n_train_rows, "validation_method": a.validation_config.method,
            "metrics": a.validation_metrics, "fold_metrics": a.fold_metrics,
            "artifact_path": str(self.model_path),
            "artifact_size_kb": round(self.model_path.stat().st_size / 1024, 1) if self.model_path.exists() else None,
        }

    # -------------------------------------------------------------- training
    def _merge_params(self, model_type: str, overrides: dict[str, Any]) -> dict[str, Any]:
        params = get_default_params(model_type)
        allowed = set(params) | _ALLOWED_EXTRA_PARAMS
        bad = [k for k in overrides if k not in allowed or k in _LOCKED_PARAMS]
        if bad:
            raise ValidationFailed(f"Unsupported/locked hyperparameters for {model_type}: {bad}. "
                                   f"Allowed: {sorted(allowed - _LOCKED_PARAMS)}")
        params.update(overrides)
        params["random_state"] = self.random_state
        return params

    def train(self, req: TrainRequest) -> dict[str, Any]:
        """Train (with validation), refit on full data, persist and activate the model."""
        features = req.features or [f for f in ALL_FEATURE_NAMES if f != "state"]
        unknown = [f for f in features if f not in ALL_FEATURE_NAMES]
        if unknown:
            raise ValidationFailed(f"Unknown features: {unknown}")
        params = self._merge_params(req.model_type, req.params)
        df = self.get_dataset()
        if len(df) < MIN_TRAIN_ROWS:
            raise ValidationFailed(f"Dataset too small ({len(df)} rows, need >= {MIN_TRAIN_ROWS}).")
        if not self._train_lock.acquire(blocking=False):
            raise TrainingBusyError("Another training job is already running.")
        try:
            logger.info("Training started: model=%s features=%d rows=%d val=%s",
                        req.model_type, len(features), len(df), req.validation.method)
            t0 = time.perf_counter()
            vcfg = ValidationConfig(method=req.validation.method, test_size=req.validation.test_size,
                                    n_splits=req.validation.n_splits, random_state=self.random_state)
            try:
                artifact = train_model(df, features, req.model_type, params, vcfg)
            except ImportError as e:
                raise ModelDependencyError(str(e)) from e
            except ValueError as e:
                raise ValidationFailed(str(e)) from e
            self._persist(artifact)
            self._artifact = artifact
            dur = round(time.perf_counter() - t0, 2)
            logger.info("Training finished in %.2fs: %s", dur, artifact.validation_metrics)
        finally:
            self._train_lock.release()

        idx = self._sample_idx(len(artifact.y_true_oof))
        fi = get_grouped_feature_importance_df(artifact).head(30)
        return {
            "model_type": artifact.model_type, "trained_at": artifact.trained_at,
            "n_train_rows": artifact.n_train_rows, "features": features, "params": params,
            "validation_method": req.validation.method, "metrics": artifact.validation_metrics,
            "fold_metrics": artifact.fold_metrics, "feature_importance": df_to_records(fi),
            "y_true_sample": artifact.y_true_oof[idx].tolist(), "y_pred_sample": artifact.y_pred_oof[idx].tolist(),
            "duration_sec": dur,
        }

    def _persist(self, artifact: TrainingArtifact) -> None:
        """Atomically save the artifact (pipeline incl. all preprocessing objects + metadata)."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.model_path.with_suffix(".tmp")
        joblib.dump(artifact, tmp)
        os.replace(tmp, self.model_path)
        logger.info("Model saved to %s", self.model_path)

    def _sample_idx(self, n: int, k: int = config.PLOT_SAMPLE_SIZE) -> np.ndarray:
        return np.sort(np.random.default_rng(self.random_state).choice(n, size=min(n, k), replace=False))

    # ------------------------------------------------------------- inference
    def _check_row(self, row: dict[str, Any], artifact: TrainingArtifact) -> dict[str, Any]:
        """Validate/coerce one feature dict. Unknown feature names are rejected; missing ones get imputed."""
        opts = category_options()
        unknown = [k for k in row if k not in ALL_FEATURE_NAMES]
        if unknown:
            raise ValidationFailed(f"Unknown features: {unknown}")
        out: dict[str, Any] = {}
        for k, v in row.items():
            if k not in artifact.selected_features:
                continue  # known but unused by this model
            if v is None:
                out[k] = np.nan
            elif k in NUMERICAL_FEATURES:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValidationFailed(f"Feature '{k}' must be a number, got {v!r}.")
                out[k] = float(v)
            elif k in BINARY_FEATURES:
                if v not in (0, 1, True, False):
                    raise ValidationFailed(f"Feature '{k}' must be 0 or 1, got {v!r}.")
                out[k] = int(v)
            else:
                if k in opts and v not in opts[k]:
                    raise ValidationFailed(f"Feature '{k}' has invalid value {v!r}. Allowed: {opts[k]}")
                out[k] = v
        return out

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        a = self._require_model()
        price = predict_single(a, self._check_row(features, a))
        logger.info("Single prediction: %.0f", price)
        return {"predicted_price": price, "model_type": a.model_type}

    def _batch_frame(self, records: list[dict[str, Any]], a: TrainingArtifact) -> pd.DataFrame:
        df = pd.DataFrame(records)
        missing = [f for f in a.selected_features if f not in df.columns]
        if missing:
            raise ValidationFailed(f"Records are missing columns required by the model: {missing}")
        for col in a.selected_features:
            if col in NUMERICAL_FEATURES or col in BINARY_FEATURES:
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError) as e:
                    raise ValidationFailed(f"Column '{col}' contains non-numeric values: {e}") from e
        return df

    def predict_many(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        a = self._require_model()
        if len(records) > config.MAX_BATCH_SIZE:
            raise ValidationFailed(f"Batch too large: {len(records)} > {config.MAX_BATCH_SIZE}.")
        res = predict_batch(a, self._batch_frame(records, a))
        logger.info("Batch prediction: %d rows", len(res))
        return {"predictions": res["predicted_price"].astype(float).tolist(), "count": len(res),
                "model_type": a.model_type}

    # ------------------------------------------------------------- analytics
    def sensitivity(self, feature: str, base_values: Optional[dict[str, Any]], n_points: int) -> dict[str, Any]:
        a = self._require_model()
        if feature not in a.selected_features:
            raise ValidationFailed(f"'{feature}' is not one of the model's features.")
        if base_values is None:
            df = self.get_dataset()[a.selected_features]
            med, mode = df.median(numeric_only=True), df.mode().iloc[0]
            base = {f: (med[f] if f in med.index else mode[f]) for f in a.selected_features}
        else:
            base = {**self._check_row(base_values, a)}
            missing = [f for f in a.selected_features if f not in base]
            base.update({f: np.nan for f in missing})
        if feature in NUMERICAL_FEATURES:
            base[feature] = 0 if pd.isna(base.get(feature)) else base[feature]
            sw = numerical_sensitivity(a, base, feature, n_points=n_points)
            kind = "numerical"
        elif feature in CATEGORICAL_FEATURES:
            cats = category_options().get(feature) or sorted(self.get_dataset()[feature].dropna().unique())
            sw = categorical_sensitivity(a, base, feature, list(cats))
            kind = "categorical"
        else:
            raise ValidationFailed(f"Sensitivity is not supported for binary feature '{feature}'.")
        return {"feature": feature, "kind": kind, "values": [_py(v) for v in sw[feature]],
                "predicted_prices": sw["predicted_price"].astype(float).tolist()}

    def pca(self, n_components: int) -> dict[str, Any]:
        """PCA of the numerical features of the active dataset (EDA)."""
        try:
            return compute_pca(self.get_dataset(), NUMERICAL_FEATURES, TARGET_COLUMN, n_components, self.random_state)
        except ValueError as e:
            raise ValidationFailed(str(e)) from e

    def aggregate(self, group_by: str) -> list[dict[str, Any]]:
        a = self._require_model()
        if group_by not in AVAILABLE_AGGREGATION_COLUMNS:
            raise ValidationFailed(f"group_by must be one of {AVAILABLE_AGGREGATION_COLUMNS}")
        return df_to_records(aggregate_by_category(a, self.get_dataset(), group_by))

    def importance(self, grouped: bool = True) -> list[dict[str, Any]]:
        a = self._require_model()
        fn = get_grouped_feature_importance_df if grouped else get_feature_importance_df
        return df_to_records(fn(a))

    def validate_on_dataset(self) -> dict[str, Any]:
        """Evaluate the active model on the full dataset (in-sample, as in the original app)."""
        a = self._require_model()
        r = evaluate_on_labeled_data(a, self.get_dataset())
        idx = self._sample_idx(len(r["y_true"]))
        pct = r["pct_residuals"]
        pct = pct[~np.isnan(pct)]
        return {"metrics": r["metrics"], "n_rows": len(r["y_true"]),
                "y_true_sample": r["y_true"][idx].tolist(), "y_pred_sample": r["y_pred"][idx].tolist(),
                "pct_residuals_sample": pct[self._sample_idx(len(pct))].tolist(),
                "pct_residual_quantiles": {str(q): float(np.quantile(pct, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
