import numpy as np
import pytest

from app.core.models import MODEL_REGISTRY, create_model, load_model


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0.4).astype(int)
    return X[:400], y[:400], X[400:], y[400:]


@pytest.mark.parametrize("kind", list(MODEL_REGISTRY))
def test_unified_interface_roundtrip(kind, data, tmp_path):
    Xtr, ytr, Xva, yva = data
    names = list("abcde")
    hp = {"n_estimators": 40} if kind != "logistic_regression" else {}
    m = create_model(kind, hp, names, 1, 1).fit(Xtr, ytr, Xva, yva)
    p = m.predict_proba(Xva)
    assert p.shape == (len(Xva),) and ((0 <= p) & (p <= 1)).all()
    imp = m.get_feature_importance()
    assert set(imp) == set(names) and max(imp, key=imp.get) == "a"
    m.save(tmp_path / "m.joblib")
    m2 = load_model(kind, tmp_path / "m.joblib")
    assert np.allclose(m2.predict_proba(Xva), p)


def test_lightgbm_early_stopping_and_learning_curves(data):
    Xtr, ytr, Xva, yva = data
    m = create_model("lightgbm", {"n_estimators": 500, "early_stopping_rounds": 5, "learning_rate": 0.3},
                     list("abcde"), 1, 1).fit(Xtr, ytr, Xva, yva)
    assert m.best_iteration < 500
    assert {"train", "valid"} <= set(m.learning_curves) and "auc" in m.learning_curves["valid"]


def test_single_class_labels_rejected(data):
    Xtr, _, _, _ = data
    with pytest.raises(ValueError):
        create_model("random_forest", {}, list("abcde"), 1, 1).fit(Xtr, np.zeros(len(Xtr), int))
