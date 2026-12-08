import pytest

from backend.config import Settings
from backend.services import llm_client


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr(llm_client.settings, "llm_api_key", "")
    monkeypatch.setattr(llm_client, "_client", None)
    with pytest.raises(llm_client.LLMConfigError, match="LLM_API_KEY"):
        llm_client.get_client()


def test_settings_read_llm_fields_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    s = Settings()
    assert s.llm_api_key == "test-key"
    assert s.llm_model == "test-model"


class FakeAPIError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"error {code}")
        self.code = code


def test_busy_response_is_retried_then_succeeds():
    calls = {"n": 0}
    waits: list[float] = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise FakeAPIError(503)
        return "ok"

    assert llm_client.call_with_retry(flaky, sleep=waits.append) == "ok"
    assert calls["n"] == 3
    assert waits == [5, 10]


def test_gives_up_after_the_last_attempt():
    def always_busy():
        raise FakeAPIError(503)

    with pytest.raises(FakeAPIError):
        llm_client.call_with_retry(always_busy, sleep=lambda s: None, attempts=3)


def test_bad_request_is_not_retried():
    calls = {"n": 0}

    def bad_request():
        calls["n"] += 1
        raise FakeAPIError(400)

    with pytest.raises(FakeAPIError):
        llm_client.call_with_retry(bad_request, sleep=lambda s: None)
    assert calls["n"] == 1


def test_dropped_connection_is_retried():
    calls = {"n": 0}

    def dropped_then_ok():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("connection reset by peer")
        return "ok"

    assert llm_client.call_with_retry(dropped_then_ok, sleep=lambda s: None) == "ok"
    assert calls["n"] == 2


def test_daily_quota_error_is_not_retried():
    calls = {"n": 0}

    def over_quota():
        calls["n"] += 1
        raise FakeAPIError(429)

    with pytest.raises(FakeAPIError):
        llm_client.call_with_retry(over_quota, sleep=lambda s: None)
    assert calls["n"] == 1