"""EDA helpers are pure pandas, so they are tested on the same tiny synthetic data as the API."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from streamlit_app import eda_stats as eda


@pytest.fixture(scope="module")
def frame(data_dir):
    df = pd.concat([pd.read_csv(data_dir / f"rossm_{s}_df.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
                    for s in ("train", "test")], ignore_index=True)
    df["weekday"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    return df


def test_promo_uplift_is_positive_and_near_truth(frame):
    work = frame[frame["Open"] == 1]
    uplift = eda.promo_uplift_by_store(work)
    assert len(uplift) == frame["Store"].nunique()
    assert uplift.between(0.2, 0.4).all()  # synthetic data was generated with +30%


def test_store_table_has_one_row_per_store(frame):
    table = eda.store_table(frame[frame["Open"] == 1])
    assert table["Store"].is_unique and len(table) == frame["Store"].nunique()
    assert {"total_sales", "mean_daily", "cv", "promo_uplift", "sales_per_customer"} <= set(table.columns)


def test_heatmap_shape_and_labels(frame):
    hm = eda.weekday_month_heatmap(frame[frame["Open"] == 1])
    assert hm.shape == (7, 12) and list(hm.index) == eda.WEEKDAYS


def test_store_month_index_centres_on_100(frame):
    idx = eda.store_month_index(frame[frame["Open"] == 1], top_n=3)
    assert len(idx) == 3
    assert np.allclose(idx.mean(axis=1), 100)


def test_holiday_effect_baseline_is_zero(frame):
    eff = eda.holiday_effect(frame[frame["Open"] == 1], "StateHoliday")
    assert eff.loc[eff["StateHoliday"] == "0", "vs_baseline_pct"].iloc[0] == pytest.approx(0)


def test_linear_fit_recovers_line():
    x = pd.Series(np.arange(50.0))
    a, b, r2 = eda.linear_fit(x, 3 * x + 2)
    assert (a, b, r2) == pytest.approx((3, 2, 1))
    assert np.isnan(eda.linear_fit(pd.Series([1.0, 1.0, 1.0]), pd.Series([1.0, 2.0, 3.0]))[0])


def test_insights_return_text(frame):
    lines = eda.insights(frame[frame["Open"] == 1], frame)
    assert len(lines) >= 4 and all(isinstance(s, str) for s in lines)
