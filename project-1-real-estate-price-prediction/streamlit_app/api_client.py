"""Thin REST client for the ML service. The ONLY way the frontend talks to the model."""
from __future__ import annotations

import os
from typing import Any, Optional

import requests

DEFAULT_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT = float(os.getenv("API_TIMEOUT", "30"))
TRAIN_TIMEOUT = float(os.getenv("API_TRAIN_TIMEOUT", "900"))


class ApiError(Exception):
    """User-friendly API failure (unreachable service, timeout, HTTP error)."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, timeout: Optional[float] = None, **kw: Any) -> Any:
        try:
            r = requests.request(method, self.base_url + path, timeout=timeout or self.timeout, **kw)
        except requests.ConnectionError as e:
            raise ApiError(f"ML service is unreachable at {self.base_url}. Is it running? "
                           "(uvicorn api.main:app --port 8000)") from e
        except requests.Timeout as e:
            raise ApiError(f"Request to {path} timed out after {timeout or self.timeout:.0f}s.") from e
        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):   # FastAPI validation errors
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail)
            raise ApiError(f"{r.status_code}: {detail}", r.status_code)
        return r.json()

    # service
    def health(self) -> dict: return self._request("GET", "/health", timeout=3)
    def resources(self) -> dict: return self._request("GET", "/system/resources", timeout=5)
    def logs(self, limit: int = 100) -> list: return self._request("GET", "/logs", params={"limit": limit})
    def schema(self) -> dict: return self._request("GET", "/schema")
    # data
    def data_summary(self) -> dict: return self._request("GET", "/data/summary", timeout=120)
    def data_sample(self, n: int = 3000) -> list:
        return self._request("GET", "/data/sample", params={"n": n}, timeout=120)
    def pca(self, n_components: int = 2) -> dict:
        return self._request("GET", "/analytics/pca", params={"n_components": n_components}, timeout=120)
    def generate_data(self, n: int, seed: int) -> dict:
        return self._request("POST", "/data/generate", json={"n": n, "seed": seed}, timeout=120)
    def upload_data(self, name: str, content: bytes) -> dict:
        return self._request("POST", "/data/upload", files={"file": (name, content, "text/csv")}, timeout=120)
    # model
    def model_info(self) -> dict: return self._request("GET", "/model/info")
    def importance(self, grouped: bool = True) -> list:
        return self._request("GET", "/model/importance", params={"grouped": grouped})
    def validate_model(self) -> dict: return self._request("GET", "/model/validate", timeout=120)
    def train(self, payload: dict) -> dict: return self._request("POST", "/train", json=payload, timeout=TRAIN_TIMEOUT)
    # inference
    def predict(self, features: dict) -> dict: return self._request("POST", "/predict", json={"features": features})
    def predict_batch(self, records: list) -> dict:
        return self._request("POST", "/predict/batch", json={"records": records}, timeout=120)
    def sensitivity(self, feature: str, base_values: Optional[dict], n_points: int = 30) -> dict:
        return self._request("POST", "/predict/sensitivity",
                             json={"feature": feature, "base_values": base_values, "n_points": n_points})
    def aggregate(self, group_by: str) -> list:
        return self._request("POST", "/analytics/aggregate", json={"group_by": group_by}, timeout=120)
