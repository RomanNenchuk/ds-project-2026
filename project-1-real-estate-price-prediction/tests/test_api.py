"""End-to-end tests of the REST API (in-process TestClient)."""
import pytest


def test_health_and_no_model(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_available"] is False and r["dataset_available"] is True


def test_predict_before_training_is_409(client):
    assert client.post("/predict", json={"features": {"city": "Austin"}}).status_code == 409
    assert client.post("/predict/batch", json={"records": [{"a": 1}]}).status_code == 409
    assert client.get("/model/info").json() == {"model_available": False}


def test_train_and_predict(trained_client):
    c = trained_client
    info = c.get("/model/info").json()
    assert info["model_available"] and info["model_type"] == "random_forest"
    assert info["params"]["random_state"] == 42
    feats = {"city": "Austin", "living_area_sqft": 1800, "bedrooms": 3, "has_pool": 1}
    p = c.post("/predict", json={"features": feats})
    assert p.status_code == 200 and p.json()["predicted_price"] > 0
    # deterministic (up to float summation order of parallel trees)
    again = c.post("/predict", json={"features": feats}).json()
    assert again["model_type"] == p.json()["model_type"]
    assert again["predicted_price"] == pytest.approx(p.json()["predicted_price"], rel=1e-9)


def test_train_response_contents(client):
    r = client.post("/train", json={"params": {"n_estimators": 20}, "validation": {"method": "kfold", "n_splits": 3}}).json()
    assert set(r["metrics"]) == {"MAE", "RMSE", "R2", "MAPE"} and len(r["fold_metrics"]) == 3
    assert r["feature_importance"] and r["n_train_rows"] == 600


def test_batch_matches_single(trained_client):
    c = trained_client
    rows = c.get("/data/sample", params={"n": 5}).json()
    batch = c.post("/predict/batch", json={"records": rows}).json()
    assert batch["count"] == 5
    single = c.post("/predict", json={"features": {k: v for k, v in rows[0].items() if k not in ("property_id", "price", "state")}}).json()
    assert abs(batch["predictions"][0] - single["predicted_price"]) < 1e-6


def test_validation_errors(trained_client):
    c = trained_client
    assert c.post("/predict", json={"features": {"bogus": 1}}).status_code == 422
    assert c.post("/predict", json={"features": {"living_area_sqft": "big"}}).status_code == 422
    assert c.post("/predict", json={"features": {"city": "Atlantis"}}).status_code == 422
    assert c.post("/predict/batch", json={"records": [{"city": "Austin"}]}).status_code == 422
    assert c.post("/predict/batch", json={"records": []}).status_code == 422
    assert c.post("/train", json={"params": {"random_state": 1}}).status_code == 422
    assert c.post("/train", json={"features": ["nope"]}).status_code == 422
    assert c.post("/train", json={"model_type": "svm"}).status_code == 422


def test_sensitivity_analytics_validate(trained_client):
    c = trained_client
    s = c.post("/predict/sensitivity", json={"feature": "living_area_sqft", "n_points": 10}).json()
    assert s["kind"] == "numerical" and len(s["predicted_prices"]) == 10
    s = c.post("/predict/sensitivity", json={"feature": "condition"}).json()
    assert s["kind"] == "categorical" and len(s["values"]) == 5
    assert c.post("/analytics/aggregate", json={"group_by": "city"}).json()
    assert c.post("/analytics/aggregate", json={"group_by": "price"}).status_code == 422
    v = c.get("/model/validate").json()
    assert v["metrics"]["R2"] > 0 and v["n_rows"] == 600
    assert c.get("/model/importance").json()


def test_model_persisted_and_reloaded(tmp_path):
    from fastapi.testclient import TestClient
    from api.main import create_app
    kw = dict(data_path=tmp_path / "d.csv", model_path=tmp_path / "m.joblib")
    with TestClient(create_app(**kw)) as c:
        c.post("/data/generate", json={"n": 300})
        c.post("/train", json={"params": {"n_estimators": 10}})
        p1 = c.post("/predict", json={"features": {"city": "Boston"}}).json()["predicted_price"]
    with TestClient(create_app(**kw)) as c2:          # fresh process-like start
        assert c2.get("/health").json()["model_available"] is True
        assert c2.post("/predict", json={"features": {"city": "Boston"}}).json()["predicted_price"] == p1


def test_logs_and_resources(trained_client):
    c = trained_client
    assert any(e["path"] == "/train" for e in c.get("/logs").json())
    assert "cpu_percent" in c.get("/system/resources").json()


def test_upload_dataset(client):
    assert client.post("/data/upload", files={"file": ("x.csv", b"a,b\n1,2\n")}).status_code == 422


def test_pca_endpoint_no_model_needed(client):
    r = client.get("/analytics/pca", params={"n_components": 3})
    assert r.status_code == 200
    d = r.json()
    assert len(d["explained_variance_ratio"]) == 3 and 0 < sum(d["explained_variance_ratio"]) <= 1
    assert set(d["projection"]) == {"PC1", "PC2", "price"}
    assert client.get("/analytics/pca", params={"n_components": 1}).status_code == 422


def test_data_summary_revision_and_sample_order(client):
    rev1 = client.get("/data/summary").json()["revision"]
    full = client.get("/data/sample", params={"n": 20000}).json()
    assert len(full) == 600 and full[0]["property_id"] == "P100000"      # whole dataset, original order
    client.post("/data/generate", json={"n": 700, "seed": 2})
    assert client.get("/data/summary").json()["revision"] != rev1        # cache-busting key for the UI
