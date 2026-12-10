"""Pydantic v2 request/response models."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.features import FEATURE_GROUPS
from ..core.params import PARAMS_BY_TYPE

ModelType = Literal["random_forest", "lightgbm", "logistic_regression"]
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$"


class TrainRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "name": "lgbm_all", "model_type": "lightgbm", "feature_groups": ["position", "similarity", "graph", "lexical"],
        "hyperparams": {"n_estimators": 400, "learning_rate": 0.05, "early_stopping_rounds": 30},
        "eval_sim_threshold": 0.7, "overwrite": False}})
    name: str = Field(pattern=NAME_PATTERN)
    model_type: ModelType
    feature_groups: list[str] = Field(default_factory=lambda: list(FEATURE_GROUPS))
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    eval_sim_threshold: float = Field(0.70, gt=0.0, le=1.0)
    overwrite: bool = False

    @field_validator("feature_groups")
    @classmethod
    def _groups(cls, v: list[str]) -> list[str]:
        bad = [g for g in v if g not in FEATURE_GROUPS]
        if bad or not v:
            raise ValueError(f"feature_groups must be a non-empty subset of {list(FEATURE_GROUPS)}; got {bad or v}")
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _hyper(self):
        self.hyperparams = PARAMS_BY_TYPE[self.model_type](**self.hyperparams).model_dump()
        return self


class _SummarizeBase(BaseModel):
    model_name: str = Field(pattern=NAME_PATTERN)
    n_sentences: int = Field(3, ge=1, le=50)
    sim_threshold: float = Field(0.70, gt=0.0, le=1.0, description="FAISS cosine threshold; 1.0 disables dedup")
    detect_title: bool = True


class SummarizeRequest(_SummarizeBase):
    text: str = Field(min_length=1, max_length=200_000)
    title: Optional[str] = Field(None, max_length=500)
    reference_summary: Optional[str] = Field(None, max_length=50_000)


class BatchItem(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    title: Optional[str] = None
    reference_summary: Optional[str] = None


class BatchSummarizeRequest(_SummarizeBase):
    items: list[BatchItem] = Field(min_length=1, max_length=50)


class SentenceOut(BaseModel):
    index: int
    text: str
    score: float
    rank: int
    selected: bool
    duplicate_of: Optional[int] = None
    similarity: Optional[float] = None


class SummarizeResponse(BaseModel):
    model_name: str
    title: Optional[str]
    title_detected: bool
    n_requested: int
    n_selected: int
    summary: str
    selected_indices: list[int]
    sentences: list[SentenceOut]
    rouge: Optional[dict[str, float]] = None
    note: Optional[str] = None


class BatchSummarizeResponse(BaseModel):
    model_name: str
    results: list[SummarizeResponse]


class EvaluateRequest(BaseModel):
    model_name: str = Field(pattern=NAME_PATTERN)
    split: Literal["val", "test"] = "test"
    n_sentences: Optional[int] = Field(None, ge=1, le=50, description="Default: reference summary length")
    sim_threshold: float = Field(0.70, gt=0.0, le=1.0)
    include_baselines: bool = True
    max_docs: Optional[int] = Field(None, ge=1)


class CompareRequest(BaseModel):
    model_names: list[str] = Field(default_factory=list, max_length=5)
    doc_ids: list[str] = Field(min_length=1, max_length=10)
    n_sentences: Optional[int] = Field(None, ge=1, le=50)
    sim_threshold: float = Field(0.70, gt=0.0, le=1.0)
    include_baselines: bool = True


class ErrorResponse(BaseModel):
    detail: Any
    code: str
