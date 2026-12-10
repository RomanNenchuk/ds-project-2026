"""Pydantic request/response schemas of the REST API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ModelType = Literal["random_forest", "xgboost", "lightgbm"]


class ValidationSpec(BaseModel):
    method: Literal["holdout", "kfold"] = "holdout"
    test_size: float = Field(0.2, gt=0.05, lt=0.5)
    n_splits: int = Field(5, ge=2, le=10)


class TrainRequest(BaseModel):
    model_type: ModelType = "random_forest"
    features: Optional[list[str]] = Field(None, description="Subset of schema features; default = all except 'state'")
    params: dict[str, Any] = Field(default_factory=dict, description="Hyperparameter overrides")
    validation: ValidationSpec = Field(default_factory=ValidationSpec)


class TrainResponse(BaseModel):
    model_type: str
    trained_at: str
    n_train_rows: int
    features: list[str]
    params: dict[str, Any]
    validation_method: str
    metrics: dict[str, float]
    fold_metrics: list[dict[str, float]]
    feature_importance: list[dict[str, Any]]
    y_true_sample: list[float]
    y_pred_sample: list[float]
    duration_sec: float


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(..., examples=[{"city": "Austin", "living_area_sqft": 1800, "bedrooms": 3}])


class PredictResponse(BaseModel):
    predicted_price: float
    model_type: str


class BatchPredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1)


class BatchPredictResponse(BaseModel):
    predictions: list[float]
    count: int
    model_type: str


class SensitivityRequest(BaseModel):
    feature: str
    base_values: Optional[dict[str, Any]] = Field(None, description="Default: dataset median/mode")
    n_points: int = Field(30, ge=5, le=100)


class SensitivityResponse(BaseModel):
    feature: str
    kind: Literal["numerical", "categorical"]
    values: list[Any]
    predicted_prices: list[float]


class AggregateRequest(BaseModel):
    group_by: str = "city"


class GenerateDataRequest(BaseModel):
    n: int = Field(20000, ge=100, le=200000)
    seed: int = 42


class HealthResponse(BaseModel):
    status: str
    model_available: bool
    dataset_available: bool
    version: str = "1.0.0"
