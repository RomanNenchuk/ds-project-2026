"""Pydantic request / response schemas."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ModelType = Literal["random_forest", "lightgbm", "mlp"]
StateHolidayValue = Literal["0", "a", "b", "c"]


class TrainRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_type: ModelType
    features: list[str] | None = Field(default=None, description="Subset of candidate features; default = all")
    params: dict[str, Any] = Field(default_factory=dict, description="Hyperparameters; defaults are filled in")
    name: str | None = Field(default=None, description="Letters, digits, '_' or '-' (max 60). Default: <type>_<timestamp>")


class ModelSummary(BaseModel):
    name: str
    kind: str
    features: list[str]
    params: dict[str, Any]
    created_at: str
    train_seconds: float
    n_train_rows: int
    metrics: dict[str, dict[str, float | None]]
    baseline_metrics: dict[str, dict[str, float | None]]


class ModelDetail(ModelSummary):
    learning_curve: dict[str, Any] | None = None
    feature_importance: dict[str, float] | None = None
    test_sample: dict[str, list[float]] | None = None  # {"actual": [...], "predicted": [...]} on Sales scale


class HealthResponse(BaseModel):
    status: str
    models: list[str]


class StoreDayInput(BaseModel):
    store: int
    date: date
    promo: int = Field(default=0, ge=0, le=1)
    school_holiday: int = Field(default=0, ge=0, le=1)
    state_holiday: StateHolidayValue = "0"
    open: int = Field(default=1, ge=0, le=1)


class PredictRequest(StoreDayInput):
    model: str


class PredictResponse(BaseModel):
    model: str
    store: int
    date: date
    open: int
    sales: float


class BatchPredictRequest(BaseModel):
    model: str
    items: list[StoreDayInput] = Field(min_length=1, max_length=20000)


class BatchPredictResponse(BaseModel):
    model: str
    predictions: list[PredictResponse]


class DayOverride(BaseModel):
    date: date
    promo: int | None = Field(default=None, ge=0, le=1)
    school_holiday: int | None = Field(default=None, ge=0, le=1)
    state_holiday: StateHolidayValue | None = None
    open: int | None = Field(default=None, ge=0, le=1)


class Scenario(BaseModel):
    promo: int = Field(default=0, ge=0, le=1)
    school_holiday: int = Field(default=0, ge=0, le=1)
    state_holiday: StateHolidayValue = "0"
    open: int = Field(default=1, ge=0, le=1)
    overrides: list[DayOverride] = Field(default_factory=list)


class ForecastRequest(BaseModel):
    model: str
    stores: list[int] = Field(min_length=1, max_length=100)
    start_date: date
    end_date: date
    scenario: Scenario | None = Field(
        default=None, description="Omit for a holdout forecast (uses the real 2015 inputs and returns actuals)"
    )


class ForecastRow(BaseModel):
    store: int
    date: date
    open: int
    forecast: float
    actual: float | None = None


class ForecastResponse(BaseModel):
    model: str
    mode: Literal["holdout", "scenario"]
    forecasts: list[ForecastRow]
    metrics: dict[str, Any] | None = None  # {"per_store": {store: metrics}, "total": metrics}
