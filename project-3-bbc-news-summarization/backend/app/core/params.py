"""Validated, CPU-friendly hyperparameters for each supported model."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RandomForestParams(_Params):
    n_estimators: int = Field(200, ge=10, le=1000)
    max_depth: Optional[int] = Field(12, ge=1, le=60)
    min_samples_leaf: int = Field(3, ge=1, le=200)
    max_features: Literal["sqrt", "log2"] = "sqrt"


class LightGBMParams(_Params):
    n_estimators: int = Field(500, ge=20, le=5000)
    learning_rate: float = Field(0.05, ge=0.005, le=0.5)
    num_leaves: int = Field(31, ge=4, le=256)
    max_depth: int = Field(-1, ge=-1, le=40)
    min_child_samples: int = Field(20, ge=1, le=500)
    subsample: float = Field(0.8, ge=0.3, le=1.0)
    colsample_bytree: float = Field(0.8, ge=0.3, le=1.0)
    reg_lambda: float = Field(1.0, ge=0.0, le=100.0)
    early_stopping_rounds: int = Field(30, ge=0, le=300)  # 0 disables early stopping


class LogisticRegressionParams(_Params):
    C: float = Field(1.0, gt=0.0, le=1000.0)
    max_iter: int = Field(300, ge=50, le=5000)
    class_weight: Optional[Literal["balanced"]] = "balanced"


PARAMS_BY_TYPE: dict[str, type[_Params]] = {
    "random_forest": RandomForestParams,
    "lightgbm": LightGBMParams,
    "logistic_regression": LogisticRegressionParams,
}
