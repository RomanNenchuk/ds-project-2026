import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.api_client import ApiClient, ApiError, ApiUnavailable  # noqa: E402


class FakeSession:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def request(self, method, url, timeout=None, **kw):
        self.calls.append((method, url, timeout))
        if self.exc:
            raise self.exc
        return self.response


class Resp:
    def __init__(self, status, body):
        self.status_code, self._b, self.text = status, body, str(body)

    def json(self):
        return self._b


def test_connection_error_maps_to_unavailable():
    c = ApiClient("http://x", FakeSession(exc=requests.ConnectionError()))
    with pytest.raises(ApiUnavailable):
        c.health()


def test_timeout_maps_to_unavailable_and_uses_kind_timeout():
    s = FakeSession(exc=requests.Timeout())
    with pytest.raises(ApiUnavailable):
        ApiClient("http://x", s).health()
    assert s.calls[0][2] == 3


def test_http_errors_carry_status_and_detail():
    c = ApiClient("http://x", FakeSession(Resp(409, {"detail": "exists", "code": "conflict"})))
    with pytest.raises(ApiError) as e:
        c.train({})
    assert e.value.status == 409 and e.value.message == "exists"


def test_validation_detail_is_readable():
    c = ApiClient("http://x", FakeSession(Resp(422, {"detail": [{"loc": ["body", "name"], "msg": "bad"}]})))
    with pytest.raises(ApiError) as e:
        c.train({})
    assert "name: bad" in e.value.message


def test_204_returns_none():
    assert ApiClient("http://x", FakeSession(Resp(204, None))).delete_model("a") is None
