"""The three models behind one interface: fit / predict_log / save / load.

Heavy libraries (lightgbm, tensorflow) are imported lazily so the service starts even if one
of them is missing; training that model then fails with a clear message.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from .features import TARGET, aggregate_importance, make_preprocessor
from .settings import SEED

logger = logging.getLogger(__name__)


class DependencyMissing(RuntimeError):
    """An optional heavy dependency (lightgbm / tensorflow) is not installed."""


# --------------------------------------------------------------------------- parameters
PARAM_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "random_forest": {
        "n_estimators": {"type": "int", "default": 100, "min": 1, "max": 1000},
        "max_depth": {"type": "int", "default": 20, "min": 1, "max": 60, "nullable": True},
        "min_samples_leaf": {"type": "int", "default": 3, "min": 1, "max": 200},
    },
    "lightgbm": {
        "n_estimators": {"type": "int", "default": 1000, "min": 1, "max": 20000},
        "learning_rate": {"type": "float", "default": 0.1, "min": 0.001, "max": 1.0},
        "num_leaves": {"type": "int", "default": 100, "min": 2, "max": 2000},
        "max_depth": {"type": "int", "default": 5, "min": -1, "max": 40},
        "colsample_bytree": {"type": "float", "default": 0.7, "min": 0.1, "max": 1.0},
    },
    "mlp": {
        "hidden_layers": {"type": "int_list", "default": [512, 256], "min": 1, "max": 4096},
        "dropout": {"type": "float", "default": 0.1, "min": 0.0, "max": 0.9},
        "learning_rate": {"type": "float", "default": 1e-4, "min": 1e-6, "max": 0.1},
        "epochs": {"type": "int", "default": 20, "min": 1, "max": 500},
        "batch_size": {"type": "int", "default": 512, "min": 8, "max": 8192},
    },
}


def _coerce(name: str, value: Any, spec: dict[str, Any]) -> Any:
    kind = spec["type"]
    if value is None:
        if spec.get("nullable"):
            return None
        raise ValueError(f"Parameter '{name}' must not be null.")
    try:
        if kind == "int_list":
            if isinstance(value, str):
                value = [v for v in value.replace(" ", "").split(",") if v]
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError
            items = [int(v) for v in value]
            if any(v < spec["min"] or v > spec["max"] for v in items):
                raise ValueError(f"values must be in [{spec['min']}, {spec['max']}]")
            return items
        if isinstance(value, bool):
            raise ValueError
        if kind == "int":
            if float(value) != int(value):
                raise ValueError
            value = int(value)
        else:
            value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' has an invalid value {value!r} (expected {kind}). {exc}".strip()) from exc
    if not spec["min"] <= value <= spec["max"]:
        raise ValueError(f"Parameter '{name}'={value} must be in [{spec['min']}, {spec['max']}].")
    return value


def validate_params(kind: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults, coerce types, reject unknown names/out-of-range values (-> HTTP 422)."""
    if kind not in PARAM_SPECS:
        raise ValueError(f"Unknown model type '{kind}'. Choose from {sorted(PARAM_SPECS)}.")
    params = params or {}
    spec = PARAM_SPECS[kind]
    unknown = sorted(set(params) - set(spec))
    if unknown:
        raise ValueError(f"Unknown parameter(s) {unknown} for '{kind}'. Allowed: {sorted(spec)}.")
    return {name: _coerce(name, params.get(name, s["default"]), s) for name, s in spec.items()}


# --------------------------------------------------------------------------- base class
class BaseSalesModel(ABC):
    kind: str = ""

    def __init__(self, features: list[str], params: dict[str, Any], seed: int = SEED) -> None:
        self.features = list(features)
        self.params = dict(params)
        self.seed = seed
        self.pre = None  # fitted ColumnTransformer

    # preprocessing is part of the model, so inference repeats training transformations exactly
    def _fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        self.pre = make_preprocessor(self.features)
        return self.pre.fit_transform(train_df[self.features]).astype(np.float32)

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.pre.transform(df[self.features]).astype(np.float32)

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, Any] | None:
        """Fit on open training days. Returns a learning curve dict or None."""

    @abstractmethod
    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        """Predict logSales."""

    @abstractmethod
    def save(self, directory: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "BaseSalesModel": ...

    def feature_importance(self) -> dict[str, float] | None:
        return None


class _SklearnStyleModel(BaseSalesModel):
    """Shared persistence (joblib) for Random Forest and LightGBM."""

    estimator: Any = None

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(self._transform(df)), dtype=float)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pre": self.pre, "estimator": self.estimator, "features": self.features,
             "params": self.params, "seed": self.seed},
            directory / "model.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "_SklearnStyleModel":
        state = joblib.load(directory / "model.joblib")
        obj = cls(state["features"], state["params"], state["seed"])
        obj.pre, obj.estimator = state["pre"], state["estimator"]
        return obj


# --------------------------------------------------------------------------- Random Forest
class RandomForestModel(_SklearnStyleModel):
    kind = "random_forest"

    def fit(self, train_df, val_df):
        X = self._fit_transform(train_df)
        self.estimator = RandomForestRegressor(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            min_samples_leaf=self.params["min_samples_leaf"],
            max_features=0.5,  # fixed: keeps one-hot data fast to train
            n_jobs=-1,
            random_state=self.seed,
        )
        self.estimator.fit(X, train_df[TARGET].to_numpy())
        return None

    def feature_importance(self):
        return aggregate_importance(self.pre, self.estimator.feature_importances_)


# --------------------------------------------------------------------------- LightGBM
class LightGBMModel(_SklearnStyleModel):
    kind = "lightgbm"

    def fit(self, train_df, val_df):
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise DependencyMissing("LightGBM is not installed (pip install lightgbm).") from exc
        Xtr = self._fit_transform(train_df)
        Xva = self._transform(val_df)
        ytr = train_df[TARGET].to_numpy()
        yva = val_df[TARGET].to_numpy()
        self.estimator = lgb.LGBMRegressor(
            n_estimators=self.params["n_estimators"],
            learning_rate=self.params["learning_rate"],
            num_leaves=self.params["num_leaves"],
            max_depth=self.params["max_depth"],
            colsample_bytree=self.params["colsample_bytree"],
            importance_type="gain",
            random_state=self.seed,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        history: dict[str, Any] = {}
        self.estimator.fit(
            Xtr, ytr,
            eval_set=[(Xtr, ytr), (Xva, yva)],  # same objects -> LightGBM treats the first as "training"
            eval_names=["train", "valid"],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.record_evaluation(history)],
        )
        return {
            "metric": "RMSE on logSales",
            "train": [float(v) for v in history["train"]["rmse"]],
            "validation": [float(v) for v in history["valid"]["rmse"]],
            "best_iteration": int(self.estimator.best_iteration_ or len(history["valid"]["rmse"])),
        }

    def feature_importance(self):
        return aggregate_importance(self.pre, self.estimator.booster_.feature_importance("gain"))


# --------------------------------------------------------------------------- Keras MLP
def _keras():
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise DependencyMissing("TensorFlow is not installed (pip install tensorflow).") from exc
    return keras


class MLPModel(BaseSalesModel):
    kind = "mlp"

    def __init__(self, features, params, seed=SEED):
        super().__init__(features, params, seed)
        self.x_scaler: StandardScaler | None = None
        self.y_scaler: StandardScaler | None = None
        self.network = None

    def fit(self, train_df, val_df):
        keras = _keras()
        keras.utils.set_random_seed(self.seed)
        Xtr = self._fit_transform(train_df)
        self.x_scaler = StandardScaler().fit(Xtr)
        self.y_scaler = StandardScaler().fit(train_df[[TARGET]].to_numpy())
        Xtr = self.x_scaler.transform(Xtr).astype(np.float32)
        Xva = self.x_scaler.transform(self._transform(val_df)).astype(np.float32)
        ytr = self.y_scaler.transform(train_df[[TARGET]].to_numpy()).ravel()
        yva = self.y_scaler.transform(val_df[[TARGET]].to_numpy()).ravel()

        layers = [keras.Input(shape=(Xtr.shape[1],))]
        for units in self.params["hidden_layers"]:
            layers += [keras.layers.Dense(units, activation="relu"),
                       keras.layers.Dropout(self.params["dropout"])]
        layers.append(keras.layers.Dense(1))  # linear output
        self.network = keras.Sequential(layers)
        self.network.compile(optimizer=keras.optimizers.Adam(self.params["learning_rate"]), loss="mae")
        hist = self.network.fit(
            Xtr, ytr, validation_data=(Xva, yva),
            epochs=self.params["epochs"], batch_size=self.params["batch_size"],
            shuffle=True, verbose=0,
        )
        return {
            "metric": "MAE (standardised logSales)",
            "train": [float(v) for v in hist.history["loss"]],
            "validation": [float(v) for v in hist.history["val_loss"]],
        }

    def predict_log(self, df):
        X = self.x_scaler.transform(self._transform(df)).astype(np.float32)
        scaled = self.network.predict(X, batch_size=4096, verbose=0)
        return self.y_scaler.inverse_transform(scaled).ravel()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.network.save(directory / "model.keras")
        joblib.dump(
            {"pre": self.pre, "x_scaler": self.x_scaler, "y_scaler": self.y_scaler,
             "features": self.features, "params": self.params, "seed": self.seed},
            directory / "mlp_state.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "MLPModel":
        keras = _keras()
        state = joblib.load(directory / "mlp_state.joblib")
        obj = cls(state["features"], state["params"], state["seed"])
        obj.pre, obj.x_scaler, obj.y_scaler = state["pre"], state["x_scaler"], state["y_scaler"]
        obj.network = keras.models.load_model(directory / "model.keras")
        return obj


MODEL_CLASSES: dict[str, type[BaseSalesModel]] = {
    "random_forest": RandomForestModel,
    "lightgbm": LightGBMModel,
    "mlp": MLPModel,
}


def create_model(kind: str, features: list[str], params: dict[str, Any], seed: int = SEED) -> BaseSalesModel:
    return MODEL_CLASSES[kind](features, params, seed)


def load_model(kind: str, directory: Path) -> BaseSalesModel:
    return MODEL_CLASSES[kind].load(directory)


def predict_sales(model: BaseSalesModel, df: pd.DataFrame) -> np.ndarray:
    """Predictions on the Sales scale (expm1 of the clipped log prediction)."""
    return np.expm1(np.clip(model.predict_log(df), 0, None))
