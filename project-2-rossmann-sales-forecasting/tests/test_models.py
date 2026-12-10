"""Train / save / load / predict round trip for each model type."""
import numpy as np
import pytest

from api.features import ALL_FEATURES, build_features
from api.models import create_model, load_model, predict_sales, validate_params
from tests.conftest import TINY_PARAMS


@pytest.mark.parametrize("kind", ["random_forest", "lightgbm", "mlp"])
def test_round_trip(kind, bundle, stats, tmp_path):
    if kind == "lightgbm":
        pytest.importorskip("lightgbm")
    if kind == "mlp":
        pytest.importorskip("tensorflow")
    train = build_features(bundle.train_open, stats)
    val = build_features(bundle.val_open, stats)
    params = validate_params(kind, TINY_PARAMS[kind])
    model = create_model(kind, ALL_FEATURES, params, seed=1)
    curve = model.fit(train, val)

    pred = predict_sales(model, val)
    assert pred.shape == (len(val),) and np.isfinite(pred).all() and (pred >= 0).all()

    if kind in ("lightgbm", "mlp"):
        assert curve["train"] and len(curve["train"]) == len(curve["validation"])
    else:
        assert curve is None
    if kind in ("random_forest", "lightgbm"):
        imp = model.feature_importance()
        assert set(imp) == set(ALL_FEATURES) and abs(sum(imp.values()) - 1) < 1e-6

    model.save(tmp_path)
    loaded = load_model(kind, tmp_path)
    assert np.allclose(pred, predict_sales(loaded, val), rtol=1e-4, atol=1e-3)


def test_feature_subset(bundle, stats):
    train = build_features(bundle.train_open, stats)
    val = build_features(bundle.val_open, stats)
    model = create_model("random_forest", ["Promo", "weekday"], validate_params("random_forest", TINY_PARAMS["random_forest"]))
    model.fit(train, val)
    assert set(model.feature_importance()) == {"Promo", "weekday"}


def test_validate_params_rejects_bad_input():
    with pytest.raises(ValueError):
        validate_params("random_forest", {"bogus": 1})
    with pytest.raises(ValueError):
        validate_params("lightgbm", {"learning_rate": 5})
    with pytest.raises(ValueError):
        validate_params("nope", {})
    assert validate_params("mlp", {"hidden_layers": "64, 32"})["hidden_layers"] == [64, 32]
