"""Loading and splitting the Rossmann CSV files."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import add_calendar, normalize_state_holiday
from .settings import VALIDATION_CUTOFF

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday",
    "StoreType", "Assortment", "CompetitionDistance",
]


class DataError(Exception):
    """Readable data problem (missing file, missing columns)."""


@dataclass
class DataBundle:
    train_all: pd.DataFrame      # all training rows (open + closed)
    test_all: pd.DataFrame       # all 2015 rows (open + closed)
    train_open: pd.DataFrame     # training rows used to fit models
    val_open: pd.DataFrame       # 2015, before the cutoff, open days  (early stopping, curves)
    holdout_open: pd.DataFrame   # 2015, from the cutoff, open days    (final test metrics)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types, rebuild calendar columns from Date and recompute logSales."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Data is missing required columns: {missing}")
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out["Store"] = out["Store"].astype(int)
    out["StateHoliday"] = normalize_state_holiday(out["StateHoliday"])
    out = add_calendar(out)
    out["logSales"] = np.log1p(out["Sales"])
    return out.sort_values(["Store", "Date"]).reset_index(drop=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"File not found: {path}. Set DATA_DIR (see .env.example) or run prepare_data.py.")
    # StateHoliday mixes '0' and letters -> must be read as string
    return prepare(pd.read_csv(path, dtype={"StateHoliday": str}))


def load_bundle(data_dir: Path) -> DataBundle:
    logger.info("Loading data from %s", data_dir)
    train = read_csv(data_dir / "rossm_train_df.csv")
    test = read_csv(data_dir / "rossm_test_df.csv")
    cutoff = pd.Timestamp(VALIDATION_CUTOFF)
    is_open = test["Open"] == 1
    return DataBundle(
        train_all=train,
        test_all=test,
        train_open=train[train["Open"] == 1].reset_index(drop=True),
        val_open=test[(test["Date"] < cutoff) & is_open].reset_index(drop=True),
        holdout_open=test[(test["Date"] >= cutoff) & is_open].reset_index(drop=True),
    )
