"""API endpoints, including error cases (needs fastapi + httpx)."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from tests.conftest import TINY_PARAMS  # noqa: E402


@pytest.fixture()
def models_dir(tmp_path):
    return tmp_path / "models"


@pytest.fixture()
def client(data_dir, models_dir):
    with TestClient(create_app(data_dir, models_dir)) as c:
        yield c


def _train_rf(client, name="rf_test"):
    return client.post("/train", json={"model_type": "random_forest", "name": name,
                                       "params": TINY_PARAMS["random_forest"]})


def test_health_and_info(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "models": []}
    info = client.get("/data/info").json()
    assert info["stores"] == [1, 2, 3, 4, 5] and "random_forest" in info["models"]


def test_no_model_yet_gives_409(client):
    payload = {"model": "x", "store": 1, "date": "2015-02-02"}
    assert client.post("/predict", json=payload).status_code == 409
    fc = {"model": "x", "stores": [1], "start_date": "2015-02-01", "end_date": "2015-02-03"}
    assert client.post("/forecast", json=fc).status_code == 409


def test_train_and_models_endpoints(client):
    r = _train_rf(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "rf_test" and set(body["metrics"]) == {"train", "validation", "test"}
    assert body["baseline_metrics"]["test"]["wape"] is not None
    assert body["feature_importance"] and body["test_sample"]["actual"]
    assert [m["name"] for m in client.get("/models").json()] == ["rf_test"]
    assert client.get("/models/rf_test").json()["kind"] == "random_forest"
    assert client.get("/health").json()["models"] == ["rf_test"]
    assert _train_rf(client).status_code == 409  # duplicate name


def test_train_validation_errors(client):
    assert client.post("/train", json={"model_type": "svm"}).status_code == 422
    assert client.post("/train", json={"model_type": "random_forest", "features": ["Customers"]}).status_code == 422
    assert client.post("/train", json={"model_type": "random_forest", "params": {"n_estimators": -3}}).status_code == 422
    assert client.post("/train", json={"model_type": "random_forest", "name": "../evil"}).status_code == 422


def test_unknown_model_404(client):
    _train_rf(client)
    assert client.get("/models/nope").status_code == 404
    assert client.delete("/models/nope").status_code == 404
    payload = {"model": "nope", "store": 1, "date": "2015-02-02"}
    assert client.post("/predict", json=payload).status_code == 404


def test_predict_single_and_batch(client):
    _train_rf(client)
    one = client.post("/predict", json={"model": "rf_test", "store": 2, "date": "2015-02-02", "promo": 1})
    assert one.status_code == 200 and one.json()["sales"] > 0
    items = [{"store": 1, "date": "2015-02-02"}, {"store": 3, "date": "2015-02-03", "promo": 1}]
    batch = client.post("/predict/batch", json={"model": "rf_test", "items": items})
    assert batch.status_code == 200 and len(batch.json()["predictions"]) == 2
    bad_store = client.post("/predict", json={"model": "rf_test", "store": 999, "date": "2015-02-02"})
    assert bad_store.status_code == 422
    bad_flag = client.post("/predict", json={"model": "rf_test", "store": 1, "date": "2015-02-02", "promo": 5})
    assert bad_flag.status_code == 422


def test_closed_day_forecasts_zero(client):
    _train_rf(client)
    r = client.post("/predict", json={"model": "rf_test", "store": 1, "date": "2015-02-02", "open": 0})
    assert r.json()["sales"] == 0
    # holdout: Sundays are closed in the synthetic data
    fc = client.post("/forecast", json={"model": "rf_test", "stores": [1], "start_date": "2015-02-01",
                                        "end_date": "2015-02-14"}).json()
    closed = [row for row in fc["forecasts"] if row["open"] == 0]
    assert closed and all(row["forecast"] == 0 for row in closed)


def test_holdout_forecast(client):
    _train_rf(client)
    r = client.post("/forecast", json={"model": "rf_test", "stores": [1, 2], "start_date": "2015-02-01",
                                       "end_date": "2015-02-28"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "holdout" and len(body["forecasts"]) == 2 * 28
    assert all(row["actual"] is not None for row in body["forecasts"])
    assert set(body["metrics"]["per_store"]) == {"1", "2"} and body["metrics"]["total"]["wape"] is not None


def test_holdout_forecast_errors(client):
    _train_rf(client)
    base = {"model": "rf_test", "stores": [1], "start_date": "2015-02-01", "end_date": "2015-02-03"}
    assert client.post("/forecast", json={**base, "end_date": "2015-12-01"}).status_code == 422
    assert client.post("/forecast", json={**base, "start_date": "2015-02-05"}).status_code == 422
    assert client.post("/forecast", json={**base, "stores": [999]}).status_code == 422


def test_scenario_forecast(client):
    _train_rf(client)
    base = {"model": "rf_test", "stores": [1], "start_date": "2015-08-03", "end_date": "2015-08-09"}
    on = client.post("/forecast", json={**base, "scenario": {"promo": 1}}).json()
    off = client.post("/forecast", json={**base, "scenario": {"promo": 0}}).json()
    assert on["mode"] == "scenario" and on["metrics"] is None
    assert all(row["actual"] is None for row in on["forecasts"])
    assert sum(r["forecast"] for r in on["forecasts"]) > sum(r["forecast"] for r in off["forecasts"])
    closed = client.post("/forecast", json={**base, "scenario": {"overrides": [{"date": "2015-08-05", "open": 0}]}}).json()
    assert [r["forecast"] for r in closed["forecasts"] if r["date"] == "2015-08-05"] == [0.0]
    bad = client.post("/forecast", json={**base, "scenario": {"overrides": [{"date": "2016-01-01"}]}})
    assert bad.status_code == 422


def test_delete_model(client, models_dir):
    _train_rf(client)
    assert client.delete("/models/rf_test").status_code == 200
    assert client.get("/models/rf_test").status_code == 404  # deleted model is unknown
    assert client.get("/models").json() == []
    assert not (models_dir / "rf_test").exists()


def test_models_survive_restart(data_dir, models_dir):
    with TestClient(create_app(data_dir, models_dir)) as first:
        assert _train_rf(first).status_code == 200
        before = first.post("/predict", json={"model": "rf_test", "store": 1, "date": "2015-02-02"}).json()["sales"]
    with TestClient(create_app(data_dir, models_dir)) as second:  # fresh process state
        assert second.get("/health").json()["models"] == ["rf_test"]
        after = second.post("/predict", json={"model": "rf_test", "store": 1, "date": "2015-02-02"}).json()["sales"]
    assert before == pytest.approx(after)


def test_other_model_types_train(client):
    pytest.importorskip("lightgbm")
    r = client.post("/train", json={"model_type": "lightgbm", "name": "lgb_test", "params": TINY_PARAMS["lightgbm"]})
    assert r.status_code == 200 and r.json()["learning_curve"]["train"]
