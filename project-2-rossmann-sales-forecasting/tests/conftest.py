"""Shared fixtures: a tiny synthetic Rossmann-like dataset so tests run in seconds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_STORES = 5


def _block(start: str, end: str, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(start, end)
    frames = []
    for store in range(1, N_STORES + 1):
        df = pd.DataFrame({"Store": store, "Date": dates})
        df["Open"] = (df["Date"].dt.dayofweek != 6).astype(int)  # closed on Sundays
        df["Promo"] = rng.integers(0, 2, len(df))
        df["SchoolHoliday"] = rng.integers(0, 2, len(df))
        df["StateHoliday"] = np.where(df["Date"].dt.day == 25, "a", "0")
        base = 3000 + 600 * store
        sales = base * (1 + 0.3 * df["Promo"]) * (1 + 0.04 * df["Date"].dt.dayofweek) + rng.normal(0, 80, len(df))
        df["Sales"] = np.where(df["Open"] == 1, sales.round().clip(lower=1), 0).astype(int)
        df["Customers"] = (df["Sales"] / 9).round().astype(int)
        df["StoreType"] = "abcd"[store % 4]
        df["Assortment"] = "ac"[store % 2]
        df["CompetitionDistance"] = 400.0 * store
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    folder = tmp_path_factory.mktemp("data")
    _block("2013-10-01", "2014-12-31", rng).to_csv(folder / "rossm_train_df.csv", index=False)
    _block("2015-01-01", "2015-05-31", rng).to_csv(folder / "rossm_test_df.csv", index=False)
    return folder


@pytest.fixture(scope="session")
def bundle(data_dir):
    from api.data import load_bundle
    return load_bundle(data_dir)


@pytest.fixture(scope="session")
def stats(bundle):
    from api.features import StoreStats
    return StoreStats.fit(bundle.train_all)


TINY_PARAMS = {
    "random_forest": {"n_estimators": 5, "max_depth": 4, "min_samples_leaf": 5},
    "lightgbm": {"n_estimators": 20, "num_leaves": 7, "max_depth": 3, "learning_rate": 0.2},
    "mlp": {"hidden_layers": [8], "epochs": 2, "batch_size": 64, "learning_rate": 0.01},
}
