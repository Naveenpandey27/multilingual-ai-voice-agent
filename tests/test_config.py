import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_defaults_point_at_documented_sonex_endpoints() -> None:
    s = Settings(_env_file=None)
    assert s.sonex_base_url == "https://api.sonexlabs.com"
    assert s.llm_provider == "sonex"
    assert s.llm_model == "vyas"
    assert s.resolved_llm_base_url == "https://api.sonexlabs.com/v1"
    assert not s.sonex_configured


def test_blank_values_are_treated_as_unset() -> None:
    s = Settings(_env_file=None, sonex_api_key="", sonex_tts_voice_id="  ")
    assert s.sonex_api_key is None
    assert s.sonex_tts_voice_id is None


def test_api_key_is_not_exposed_in_repr() -> None:
    s = Settings(_env_file=None, sonex_api_key="vsk_super_secret")
    assert "vsk_super_secret" not in repr(s)
    assert "vsk_super_secret" not in str(s.model_dump())


def test_sonex_llm_reuses_sonex_key_unless_llm_key_is_set() -> None:
    s = Settings(_env_file=None, sonex_api_key="k")
    assert s.resolved_llm_api_key is not None
    assert s.resolved_llm_api_key.get_secret_value() == "k"
    # LLM_API_KEY always wins, so the LLM can be billed/rotated independently of Sonex.
    s = Settings(_env_file=None, sonex_api_key="k", llm_api_key="other")
    assert s.resolved_llm_api_key.get_secret_value() == "other"


def test_system_prompt_sources(tmp_path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("From file.", encoding="utf-8")
    assert Settings(_env_file=None, system_prompt_path=str(prompt_file)).load_system_prompt() == "From file."
    assert Settings(_env_file=None, system_prompt="From env.", system_prompt_path=str(prompt_file)).load_system_prompt() == "From env."
    missing = Settings(_env_file=None, system_prompt_path=str(tmp_path / "nope.txt"))
    assert "voice assistant" in missing.load_system_prompt()


def test_openai_compatible_requires_base_url() -> None:
    with pytest.raises(ValidationError, match="LLM_BASE_URL"):
        Settings(_env_file=None, llm_provider="openai_compatible")


def test_rejects_unsupported_sample_rate() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, sonex_tts_sample_rate=12345)


def test_reads_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SONEX_TTS_SAMPLE_RATE", "16000")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    s = Settings(_env_file=None)
    assert s.sonex_tts_sample_rate == 16000
    assert s.llm_provider == "mock"


def test_env_example_loads_as_is() -> None:
    """`cp .env.example .env` must give a backend that starts (no blank booleans etc.)."""
    settings = Settings(_env_file=".env.example")
    assert settings.environment == "development"
    assert settings.sonex_api_key is None and settings.api_auth_token is None
