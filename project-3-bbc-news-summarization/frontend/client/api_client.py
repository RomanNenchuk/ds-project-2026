"""Thin REST client for the ML service. The UI talks to the backend ONLY through this module."""
from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUTS = {"health": 3, "meta": 15, "read": 60, "summarize": 60, "evaluate": 300, "train": 900}  # seconds


class ApiError(Exception):
    def __init__(self, status: int, detail: Any, code: str = ""):
        self.status, self.detail, self.code = status, detail, code
        super().__init__(self.message)

    @property
    def message(self) -> str:
        d = self.detail
        if isinstance(d, list):
            return "; ".join(f"{'.'.join(map(str, e.get('loc', [])[1:]))}: {e.get('msg')}" for e in d)
        return str(d)


class ApiUnavailable(ApiError):
    def __init__(self, detail: str):
        super().__init__(0, detail, "unreachable")


class ApiClient:
    def __init__(self, base_url: str | None = None, session: requests.Session | None = None):
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        self.session = session or requests.Session()

    def _request(self, method: str, path: str, kind: str = "read", **kw) -> Any:
        try:
            r = self.session.request(method, self.base_url + path, timeout=TIMEOUTS[kind], **kw)
        except requests.Timeout as exc:
            raise ApiUnavailable(f"request to {path} timed out after {TIMEOUTS[kind]}s") from exc
        except requests.RequestException as exc:
            raise ApiUnavailable(f"cannot reach the API at {self.base_url}") from exc
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = {"detail": r.text[:300]}
            raise ApiError(r.status_code, body.get("detail", body), body.get("code", ""))
        return None if r.status_code == 204 else r.json()

    # system / dataset
    def health(self): return self._request("GET", "/health", "health")
    def features(self): return self._request("GET", "/features", "meta")
    def dataset_info(self): return self._request("GET", "/dataset/info", "meta")
    def reload_dataset(self): return self._request("POST", "/dataset/reload", "read")
    def eda(self, categories=None):
        return self._request("GET", "/dataset/eda", params={"categories": ",".join(categories)} if categories else None)
    def feature_distributions(self, features, categories=None, max_rows=4000):
        p = {"features": ",".join(features), "max_rows": max_rows}
        if categories: p["categories"] = ",".join(categories)
        return self._request("GET", "/dataset/feature-distributions", "evaluate", params=p)
    def documents(self, split="test", category=None, limit=200, offset=0):
        p = {"split": split, "limit": limit, "offset": offset}
        if category: p["category"] = category
        return self._request("GET", "/dataset/documents", params=p)
    def document(self, doc_id): return self._request("GET", f"/dataset/documents/{doc_id}", "meta")
    # models
    def list_models(self): return self._request("GET", "/models", "meta")["items"]
    def get_model(self, name): return self._request("GET", f"/models/{name}", "meta")
    def delete_model(self, name): return self._request("DELETE", f"/models/{name}", "meta")
    def train(self, payload): return self._request("POST", "/models/train", "train", json=payload)
    def baselines(self, split="test"): return self._request("GET", "/baselines", "evaluate", params={"split": split})
    # inference / evaluation
    def summarize(self, payload): return self._request("POST", "/summarize", "summarize", json=payload)
    def summarize_batch(self, payload): return self._request("POST", "/summarize/batch", "summarize", json=payload)
    def evaluate(self, payload): return self._request("POST", "/evaluate", "evaluate", json=payload)
    def compare(self, payload): return self._request("POST", "/compare", "evaluate", json=payload)
