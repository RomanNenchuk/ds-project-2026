"""Feature engineering and preprocessing.

Leakage rules implemented here:
* ``Customers`` is never a feature (it is only known after the day ends).
* ``logMonthSales`` and the naive baseline are computed from the TRAINING period only
  (``StoreStats.fit``) and re-used at inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = ["Promo", "SchoolHoliday", "logMonthSales", "CompetitionDistance"]
CATEGORICAL_FEATURES = ["Store", "StateHoliday", "StoreType", "Assortment", "weekday", "monthday", "month"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
STORE_ATTRIBUTES = ["StoreType", "Assortment", "CompetitionDistance"]
TARGET = "logSales"


class UnknownStoreError(ValueError):
    """Raised when a store was not present in the training data."""


def normalize_state_holiday(s: pd.Series) -> pd.Series:
    """StateHoliday mixes '0' with letters; always keep it a clean string."""
    return s.astype(str).str.strip().replace({"0.0": "0", "nan": "0"})


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features always come from the date, so training and scenarios agree."""
    out = df.copy()
    dates = pd.to_datetime(out["Date"])
    out["Date"] = dates
    out["year"] = dates.dt.year
    out["month"] = dates.dt.month
    out["monthday"] = dates.dt.day
    out["weekday"] = dates.dt.dayofweek
    return out


def validate_features(features: list[str] | None) -> list[str]:
    """Return the selected features in canonical order (default: all)."""
    if features is None:
        return list(ALL_FEATURES)
    unknown = sorted(set(features) - set(ALL_FEATURES))
    if unknown:
        raise ValueError(f"Unknown feature(s) {unknown}. Allowed: {ALL_FEATURES}")
    if not features:
        raise ValueError("Select at least one feature.")
    return [f for f in ALL_FEATURES if f in set(features)]


@dataclass
class StoreStats:
    """Everything learned from the training period that is needed at inference time."""

    store_attrs: pd.DataFrame      # index Store -> StoreType, Assortment, CompetitionDistance
    log_month_sales: pd.Series     # index Store -> log1p(mean monthly total sales)
    weekday_mean: pd.Series        # index (Store, weekday) -> mean Sales on open days
    store_mean: pd.Series          # index Store -> mean Sales on open days
    global_mean: float

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "StoreStats":
        """``train`` = all training-period rows (open and closed)."""
        train = add_calendar(train)
        open_days = train[train["Open"] == 1]
        monthly = train.groupby(["Store", train["Date"].dt.to_period("M")])["Sales"].sum()
        return cls(
            store_attrs=train.groupby("Store")[STORE_ATTRIBUTES].first(),
            log_month_sales=np.log1p(monthly.groupby(level="Store").mean()),
            weekday_mean=open_days.groupby(["Store", "weekday"])["Sales"].mean(),
            store_mean=open_days.groupby("Store")["Sales"].mean(),
            global_mean=float(open_days["Sales"].mean()),
        )

    def baseline_predict(self, df: pd.DataFrame) -> np.ndarray:
        """Naive baseline on the Sales scale: store's mean training sales for that weekday."""
        idx = pd.MultiIndex.from_arrays([df["Store"].to_numpy(), df["weekday"].to_numpy()])
        pred = self.weekday_mean.reindex(idx).to_numpy(dtype=float)
        fallback = df["Store"].map(self.store_mean).to_numpy(dtype=float)
        pred = np.where(np.isnan(pred), fallback, pred)
        return np.where(np.isnan(pred), self.global_mean, pred)


def build_features(df: pd.DataFrame, stats: StoreStats) -> pd.DataFrame:
    """Add all candidate features to ``df`` (needs Store, Date, Promo, SchoolHoliday, StateHoliday)."""
    out = add_calendar(df)
    unknown = sorted(int(s) for s in set(out["Store"].unique()) - set(stats.store_attrs.index))
    if unknown:
        raise UnknownStoreError(f"Store(s) {unknown} were not in the training data.")
    out = out.drop(columns=[c for c in STORE_ATTRIBUTES if c in out.columns])
    out = out.join(stats.store_attrs, on="Store")
    out["logMonthSales"] = out["Store"].map(stats.log_month_sales)
    out["StateHoliday"] = normalize_state_holiday(out["StateHoliday"])
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str)
    return out


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    """Impute numerics, impute + one-hot encode categoricals. Fitted on training data only."""
    num = [f for f in NUMERIC_FEATURES if f in features]
    cat = [f for f in CATEGORICAL_FEATURES if f in features]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num))
    if cat:
        parts.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
            ]),
            cat,
        ))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0)


def aggregate_importance(pre: ColumnTransformer, importances) -> dict[str, float]:
    """Sum importances of one-hot columns back to the original feature; normalise to 1."""
    importances = np.asarray(importances, dtype=float)
    result: dict[str, float] = {}
    pos = 0
    for name, transformer, cols in pre.transformers_:
        if name == "num":
            for col in cols:
                result[col] = float(importances[pos])
                pos += 1
        elif name == "cat":
            ohe = transformer.named_steps["onehot"]
            for col, cats in zip(cols, ohe.categories_):
                result[col] = float(importances[pos:pos + len(cats)].sum())
                pos += len(cats)
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}
    return dict(sorted(result.items(), key=lambda kv: kv[1], reverse=True))
