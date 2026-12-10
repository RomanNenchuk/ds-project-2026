"""Unified model interface: fit / predict_proba / get_feature_importance / save / load."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .params import PARAMS_BY_TYPE


class BaseModel(ABC):
    model_type: str = ""

    def __init__(self, params: dict | None = None, feature_names: list[str] | None = None,
                 seed: int = 42, n_jobs: int = 2):
        self.params = PARAMS_BY_TYPE[self.model_type](**(params or {})).model_dump()
        self.feature_names = feature_names or []
        self.seed, self.n_jobs = seed, n_jobs
        self.estimator = None
        self.learning_curves: dict | None = None
        self.best_iteration: int | None = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> "BaseModel": ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of ``is_summary = 1`` for each row."""

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]: ...

    def save(self, path: str | Path) -> None:
        joblib.dump(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> "BaseModel":
        state = joblib.load(path)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        return obj

    def _named(self, values) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.feature_names, values)}


def _check(y):
    if len(np.unique(y)) < 2:
        raise ValueError("training labels contain a single class")


class RandomForestModel(BaseModel):
    model_type = "random_forest"

    def fit(self, X, y, X_val=None, y_val=None):
        _check(y)
        self.estimator = RandomForestClassifier(class_weight="balanced_subsample", random_state=self.seed,
                                                n_jobs=self.n_jobs, **self.params).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1]

    def get_feature_importance(self):
        return self._named(self.estimator.feature_importances_)


class LogisticRegressionModel(BaseModel):
    model_type = "logistic_regression"

    def fit(self, X, y, X_val=None, y_val=None):
        _check(y)
        self.estimator = LogisticRegression(solver="lbfgs", random_state=self.seed, **self.params).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1]

    def get_feature_importance(self):
        return self._named(np.abs(self.estimator.coef_[0]))  # features are standardised -> comparable


class LightGBMModel(BaseModel):
    model_type = "lightgbm"

    def fit(self, X, y, X_val=None, y_val=None):
        _check(y)
        p = dict(self.params)
        rounds, early = p.pop("n_estimators"), p.pop("early_stopping_rounds")
        params = dict(objective="binary", metric=["binary_logloss", "auc"], seed=self.seed, verbosity=-1,
                      num_threads=self.n_jobs, bagging_freq=1, bagging_fraction=p.pop("subsample"),
                      feature_fraction=p.pop("colsample_bytree"), lambda_l2=p.pop("reg_lambda"), **p)
        dtrain = lgb.Dataset(X, label=y, feature_name=self.feature_names, free_raw_data=False)
        sets, names, cbs, hist = [dtrain], ["train"], [], {}
        if X_val is not None:
            sets.append(lgb.Dataset(X_val, label=y_val, reference=dtrain))
            names.append("valid")
            if early > 0:
                cbs.append(lgb.early_stopping(early, first_metric_only=True, verbose=False))
        cbs.append(lgb.record_evaluation(hist))
        self.estimator = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=sets, valid_names=names,
                                   callbacks=cbs)
        self.best_iteration = int(self.estimator.best_iteration) or int(self.estimator.current_iteration())
        self.learning_curves = {s: {m: [float(v) for v in vals] for m, vals in ms.items()} for s, ms in hist.items()}
        return self

    def predict_proba(self, X):
        return self.estimator.predict(X, num_iteration=self.best_iteration)

    def get_feature_importance(self):
        return self._named(self.estimator.feature_importance(importance_type="gain"))


MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "random_forest": RandomForestModel,
    "lightgbm": LightGBMModel,
    "logistic_regression": LogisticRegressionModel,
}


def create_model(model_type: str, params: dict | None, feature_names: list[str], seed: int, n_jobs: int) -> BaseModel:
    return MODEL_REGISTRY[model_type](params, feature_names, seed, n_jobs)


def load_model(model_type: str, path: str | Path) -> BaseModel:
    return MODEL_REGISTRY[model_type].load(path)
