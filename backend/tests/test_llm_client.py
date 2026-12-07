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