"""Thin REST client. The Streamlit pages talk to the ML service only through this module."""
from __future__ import annotations

from typing import Any

import requests


class ApiUnavailable(Exception):
    """The service cannot be reached (not running, wrong URL, timeout)."""


class ApiError(Exception):
    """The service answered with an HTTP error."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 30, train_timeout: float = 3600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.train_timeout = train_timeout

    def _request(self, method: str, path: str, timeout: float | None = None, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(method, url, timeout=timeout or self.timeout, **kwargs)
        except requests.ConnectionError as exc:
            raise ApiUnavailable(
                f"Cannot reach the ML service at {self.base_url}. "
                "Start it with: uvicorn api.main:app --port 8000 (from the project folder)."
            ) from exc
        except requests.Timeout as exc:
            raise ApiUnavailable(f"The ML service did not answer within the timeout ({url}).") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if isinstance(detail, list):  # pydantic validation errors
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail)
            raise ApiError(response.status_code, str(detail))
        return response.json()

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=5)

    def data_info(self) -> dict:
        return self._request("GET", "/data/info")

    def train(self, payload: dict) -> dict:
        return self._request("POST", "/train", timeout=self.train_timeout, json=payload)

    def list_models(self) -> list[dict]:
        return self._request("GET", "/models")

    def get_model(self, name: str) -> dict:
        return self._request("GET", f"/models/{name}")

    def delete_model(self, name: str) -> dict:
        return self._request("DELETE", f"/models/{name}")

    def predict(self, payload: dict) -> dict:
        return self._request("POST", "/predict", json=payload)

    def predict_batch(self, payload: dict) -> dict:
        return self._request("POST", "/predict/batch", json=payload)

    def forecast(self, payload: dict) -> dict:
        return self._request("POST", "/forecast", json=payload)
