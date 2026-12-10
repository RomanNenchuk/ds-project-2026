"""Shared fixtures: an isolated API instance (tmp data/model dirs) with a small dataset."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))            # so `import api` works from any cwd

from api.main import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    app = create_app(data_path=tmp_path / "data" / "props.csv", model_path=tmp_path / "models" / "m.joblib")
    with TestClient(app) as c:
        assert c.post("/data/generate", json={"n": 600, "seed": 1}).status_code == 200
        yield c


@pytest.fixture()
def trained_client(client):
    r = client.post("/train", json={"params": {"n_estimators": 20}})
    assert r.status_code == 200, r.text
    return client
