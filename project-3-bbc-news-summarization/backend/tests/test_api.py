import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="module")
def client(settings):
    return TestClient(create_app(settings))


@pytest.fixture(scope="module")
def trained(client):
    r = client.post("/models/train", json={"name": "lr1", "model_type": "logistic_regression"})
    assert r.status_code == 200, r.text
    return r.json()


def test_health_and_dataset(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/dataset/info").json()
    assert info["is_demo_data"] and set(info["split_counts"]) == set(info["categories"])


def test_train_report_has_baselines_and_curves(trained):
    rep = trained["report"]
    assert {"model", "lead_n", "textrank"} <= set(rep["summarization"]["systems"])
    assert rep["curves"]["roc"]["fpr"] and len(rep["confusion_matrix"]) == 2
    assert 0.5 < rep["classification"]["test"]["roc_auc"] <= 1


def test_duplicate_name_is_409(client, trained):
    assert client.post("/models/train", json={"name": "lr1", "model_type": "logistic_regression"}).status_code == 409
    ok = client.post("/models/train", json={"name": "lr1", "model_type": "logistic_regression", "overwrite": True})
    assert ok.status_code == 200


@pytest.mark.parametrize("payload", [
    {"name": "x", "model_type": "svm"},
    {"name": "bad name!", "model_type": "lightgbm"},
    {"name": "x", "model_type": "lightgbm", "hyperparams": {"nope": 1}},
    {"name": "x", "model_type": "random_forest", "hyperparams": {"n_estimators": 1}},
    {"name": "x", "model_type": "lightgbm", "feature_groups": ["bogus"]},
])
def test_training_validation_is_422(client, payload):
    assert client.post("/models/train", json=payload).status_code == 422


def test_unknown_model_and_document_are_404(client, trained):
    assert client.get("/models/missing").status_code == 404
    assert client.delete("/models/missing").status_code == 404
    assert client.post("/summarize", json={"model_name": "missing", "text": "A. B."}).status_code == 404
    assert client.get("/dataset/documents/nope-1").status_code == 404
    assert client.post("/compare", json={"model_names": ["lr1"], "doc_ids": ["nope-1"]}).status_code == 404


def test_summarize_validation_and_result(client, trained):
    assert client.post("/summarize", json={"model_name": "lr1", "text": ""}).status_code == 422
    assert client.post("/summarize", json={"model_name": "lr1", "text": "x", "n_sentences": 0}).status_code == 422
    assert client.post("/summarize", json={"model_name": "lr1", "text": "!!! ..."}).status_code == 422
    doc = client.get("/dataset/documents", params={"split": "test", "limit": 1}).json()["items"][0]
    full = client.get(f"/dataset/documents/{doc['doc_id']}").json()
    r = client.post("/summarize", json={"model_name": "lr1", "text": full["text"], "title": full["title"],
                                        "n_sentences": 2, "reference_summary": full["reference_summary"]}).json()
    assert r["n_selected"] <= 2 and r["selected_indices"] == sorted(r["selected_indices"])
    assert r["rouge"]["rouge1"] > 0 and len(r["sentences"]) == full["n_sentences"]


def test_batch_evaluate_compare(client, trained):
    b = client.post("/summarize/batch", json={"model_name": "lr1", "items": [{"text": "One. Two. Three. Four."}] * 2})
    assert b.status_code == 200 and len(b.json()["results"]) == 2
    ev = client.post("/evaluate", json={"model_name": "lr1", "max_docs": 10}).json()
    assert ev["n_docs"] == 10 and "lead_n" in ev["systems"] and ev["dataset_matches_model"]
    ids = [d["doc_id"] for d in client.get("/dataset/documents", params={"split": "test", "limit": 2}).json()["items"]]
    cmp = client.post("/compare", json={"model_names": ["lr1"], "doc_ids": ids}).json()
    assert set(cmp["items"][0]["systems"]) == {"lr1", "lead_n", "textrank"}


def test_delete_model(client, trained):
    assert client.delete("/models/lr1").status_code == 204
    assert client.get("/models/lr1").status_code == 404


def test_eda_endpoints(client):
    e = client.get("/dataset/eda").json()
    assert e["lead_bias"]["absolute"][0]["rate"] > e["lead_bias"]["absolute"][-1]["rate"] - 1
    f = client.get("/dataset/feature-distributions", params={"features": "pos_rel,textrank"}).json()
    assert len(f["label"]) == len(f["values"]["pos_rel"])
    assert client.get("/dataset/feature-distributions", params={"features": "nope"}).status_code == 422


def test_dataset_unavailable_is_409(tmp_path):
    from app.config import Settings
    s = Settings(data_dir=tmp_path / "x", models_dir=tmp_path / "m", allow_sample=False, log_level="WARNING")
    c = TestClient(create_app(s))
    assert c.get("/dataset/info").status_code == 409
    assert c.post("/models/train", json={"name": "a", "model_type": "lightgbm"}).status_code == 409
    assert c.get("/health").status_code == 200
