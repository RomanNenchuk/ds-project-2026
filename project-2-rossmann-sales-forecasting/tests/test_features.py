"""Feature building and the leakage rules."""
import numpy as np
import pandas as pd

from api.features import ALL_FEATURES, StoreStats, aggregate_importance, build_features, make_preprocessor
from api.settings import VALIDATION_CUTOFF


def test_state_holiday_is_read_as_string(bundle):
    values = set(bundle.train_all["StateHoliday"].unique())
    assert values <= {"0", "a", "b", "c"}
    assert all(isinstance(v, str) for v in values)


def test_customers_is_never_a_feature(bundle, stats):
    assert "Customers" not in ALL_FEATURES
    X = build_features(bundle.train_open, stats)
    pre = make_preprocessor(ALL_FEATURES).fit(X[ALL_FEATURES])
    assert not any("Customers" in n for n in pre.get_feature_names_out())


def test_closed_days_are_excluded_from_training_frames(bundle):
    assert (bundle.train_open["Open"] == 1).all()
    assert (bundle.train_all["Open"] == 0).any()
    assert (bundle.val_open["Open"] == 1).all() and (bundle.holdout_open["Open"] == 1).all()


def test_time_split_is_respected(bundle):
    assert bundle.train_all["Date"].max() < bundle.test_all["Date"].min()
    cutoff = pd.Timestamp(VALIDATION_CUTOFF)
    assert bundle.val_open["Date"].max() < cutoff <= bundle.holdout_open["Date"].min()


def test_log_month_sales_uses_training_period_only(bundle):
    train = bundle.train_all
    monthly = train[train["Store"] == 1].groupby(train["Date"].dt.to_period("M"))["Sales"].sum()
    expected = np.log1p(monthly.mean())
    stats = StoreStats.fit(train)
    assert stats.log_month_sales.loc[1] == np.float64(expected)

    # changing the 2015 data must not change anything that was learned from training
    tampered = bundle.test_all.copy()
    tampered["Sales"] = tampered["Sales"] * 100
    assert StoreStats.fit(train).log_month_sales.equals(stats.log_month_sales)
    X = build_features(tampered, stats)
    assert np.allclose(X.loc[X["Store"] == 1, "logMonthSales"], expected)


def test_build_features_adds_all_candidates(bundle, stats):
    X = build_features(bundle.holdout_open, stats)
    for col in ALL_FEATURES:
        assert col in X.columns
    assert X["weekday"].isin([str(i) for i in range(7)]).all()
    assert not X[ALL_FEATURES].isna().any().any()


def test_preprocessor_ignores_unseen_categories(bundle, stats):
    X = build_features(bundle.train_open, stats)
    pre = make_preprocessor(ALL_FEATURES).fit(X[ALL_FEATURES])
    new = X.head(3).copy()
    new["StateHoliday"] = "z"
    assert pre.transform(new[ALL_FEATURES]).shape[0] == 3


def test_aggregate_importance_maps_back_to_original_features(bundle, stats):
    X = build_features(bundle.train_open, stats)
    pre = make_preprocessor(ALL_FEATURES).fit(X[ALL_FEATURES])
    n = len(pre.get_feature_names_out())
    agg = aggregate_importance(pre, np.ones(n))
    assert set(agg) == set(ALL_FEATURES)
    assert abs(sum(agg.values()) - 1) < 1e-9


def test_baseline_uses_training_weekday_means(bundle, stats):
    X = build_features(bundle.holdout_open, stats)
    pred = stats.baseline_predict(X)
    assert len(pred) == len(X) and np.isfinite(pred).all() and (pred > 0).all()
