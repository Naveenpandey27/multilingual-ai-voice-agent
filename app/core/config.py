"""Application configuration, loaded from environment variables and an optional ``.env`` file.

Secrets are stored as :class:`pydantic.SecretStr` so they never appear in ``repr()``,
logs or error messages. Only the backend reads this module; the Streamlit frontend
never imports it, so provider keys never reach the browser.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Limits documented in the Sonex Labs API reference (https://docs.sonexlabs.com/api-reference).
SONEX_STT_MAX_BYTES = 10 * 1024 * 1024  # POST /v1/transcribe: 10 MB
SONEX_STT_MAX_SECONDS = 600.0  # POST /v1/transcribe: 10 minutes
SONEX_TTS_MAX_CHARS = 5000  # POST /v1/speech: 5,000 characters
SONEX_TTS_OUTPUT_FORMATS = ("wav", "mp3", "ogg", "opus", "mulaw")
SONEX_TTS_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)

# Used only if neither SYSTEM_PROMPT nor the file at SYSTEM_PROMPT_PATH is available.
DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly, helpful voice assistant who speaks Hindi, English and Hinglish. "
    "Your replies are converted to speech, so answer in one to three short sentences of "
    "natural spoken language. Do not use markdown, bullet points, emojis, URLs or code. "
    "Use the earlier conversation to understand follow-up questions. If a request is "
    "ambiguous, ask one short clarifying question. Do not invent facts; you have no "
    "internet access or live data. If you are not sure, say so briefly."
)

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """All runtime configuration for the backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application -------------------------------------------------------------------
    app_name: str = "Multilingual AI Voice Agent"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False
    # Browser origins allowed to call the API directly, e.g.
    # CORS_ALLOW_ORIGINS=https://my-app.streamlit.app,https://other.example.com
    # (a JSON list also works). The Streamlit frontend calls the API from its server, so
    # it does not need CORS; this is for browser-based clients.
    cors_allow_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Interactive API docs (/docs, /openapi.json). Default: on except in production.
    enable_api_docs: bool | None = None

    # --- Access control and abuse protection -------------------------------------------
    # When set, every /api/* request needs "Authorization: Bearer <token>". Strongly
    # recommended whenever the backend is reachable by anyone but you.
    api_auth_token: SecretStr | None = None
    # ENVIRONMENT=production refuses to start without API_AUTH_TOKEN unless this is
    # true (for example when an authenticating proxy sits in front of the backend).
    allow_unauthenticated: bool = False
    # Expensive requests (anything that calls Sonex or the LLM) per client per minute.
    # Protects provider credits from runaway clients. 0 disables.
    rate_limit_per_minute: int = Field(30, ge=0)
    # Voice turns processed at the same time; others wait. Keeps us under Sonex's
    # documented 5 requests/second and bounds memory use.
    max_concurrent_turns: int = Field(4, ge=1, le=64)

    # --- Sonex Labs (Valmiki STT + Pāṇini TTS) -----------------------------------------
    sonex_api_key: SecretStr | None = None
    sonex_base_url: str = "https://api.sonexlabs.com"
    sonex_timeout_seconds: float = Field(30.0, gt=0)
    sonex_max_retries: int = Field(3, ge=0, le=10)
    sonex_backoff_base_seconds: float = Field(0.5, ge=0)
    sonex_tts_voice_id: str | None = None
    sonex_tts_output_format: Literal["wav", "mp3", "ogg", "opus", "mulaw"] = "mp3"
    sonex_tts_sample_rate: int = 24000
    sonex_tts_speed: float = Field(1.0, ge=0.5, le=2.0)

    # --- LLM ---------------------------------------------------------------------------
    llm_provider: Literal["sonex", "openai_compatible", "mock"] = "sonex"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = "vyas"
    llm_temperature: float = Field(0.7, ge=0, le=2)
    llm_max_tokens: int = Field(300, gt=0)
    llm_timeout_seconds: float = Field(60.0, gt=0)
    # Upper bound for one reply including the provider's retries.
    llm_deadline_seconds: float = Field(90.0, gt=0)
    # SYSTEM_PROMPT (if set) wins over the file at SYSTEM_PROMPT_PATH.
    system_prompt: str | None = None
    system_prompt_path: str = "config/system_prompt.txt"
    # --- Web search (Groq) --------------------------------------------------------------
    # Questions that need the web go to Groq's gpt-oss model with its built-in
    # browser_search tool (https://console.groq.com/docs/browser-search).
    # auto: live-data questions and questions the main model cannot answer; always:
    # every question; off: never. Only active when GROQ_API_KEY is set.
    web_search_mode: Literal["auto", "always", "off"] = "auto"
    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: Literal["openai/gpt-oss-20b", "openai/gpt-oss-120b"] = "openai/gpt-oss-20b"
    # Groq recommends "low" for browsing: higher effort means longer, costlier searches.
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    # Reasoning models spend tokens on thinking and searching before the answer.
    groq_max_tokens: int = Field(2048, ge=256, le=65536)
    groq_timeout_seconds: float = Field(60.0, gt=0)

    reply_max_chars: int = Field(600, ge=50, le=SONEX_TTS_MAX_CHARS)
    reply_max_sentences: int = Field(5, ge=1, le=50)

    # --- Conversation ------------------------------------------------------------------
    conversation_backend: Literal["memory", "sqlite"] = "memory"
    sqlite_path: str = "data/conversations.db"
    max_history_turns: int = Field(10, ge=0, le=100)
    max_history_chars: int = Field(6000, ge=0)
    max_conversations: int = Field(1000, ge=1)  # in-memory backend only
    # Delete conversations idle for longer than this. 0 keeps them forever.
    conversation_ttl_hours: float = Field(24.0, ge=0)

    # --- Audio input -------------------------------------------------------------------
    max_audio_bytes: int = Field(SONEX_STT_MAX_BYTES, gt=0, le=SONEX_STT_MAX_BYTES)
    max_audio_seconds: float = Field(SONEX_STT_MAX_SECONDS, gt=0, le=SONEX_STT_MAX_SECONDS)
    # If Valmiki cannot read a compressed upload (MP3, M4A, OGG, ...), convert it to
    # 16 kHz WAV and try once more. Needs the `av` package (in requirements).
    stt_convert_rejected_audio: bool = True

    # --- Speech generation (Pāṇini) ----------------------------------------------------
    tts_voice_config_path: str = "config/voices.json"
    tts_voice_cache_seconds: float = Field(300.0, ge=0)
    tts_audio_dir: str | None = None  # default: <system temp>/voice-agent-tts
    tts_audio_ttl_seconds: int = Field(900, ge=30)
    tts_audio_max_files: int = Field(200, ge=1)
    tts_log_path: str = "data/tts/generations.jsonl"
    tts_log_text: bool = False  # store spoken text in metadata (off: only length + hash)

    # --- Experiments -------------------------------------------------------------------
    stt_experiment_log_path: str = "data/experiments/valmiki_stt.jsonl"
    # Metadata of every pipeline turn (timings, languages, errors, usage; no text/audio).
    pipeline_log_path: str = "data/pipeline/turns.jsonl"

    @field_validator(
        "sonex_api_key",
        "llm_api_key",
        "groq_api_key",
        "api_auth_token",
        "system_prompt",
        "llm_base_url",
        "sonex_tts_voice_id",
        "tts_audio_dir",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        """Treat empty strings from ``.env`` (``KEY=``) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _parse_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return json.loads(text)
            return [part.strip().rstrip("/") for part in text.split(",") if part.strip()]
        return value

    @field_validator("sonex_tts_sample_rate")
    @classmethod
    def _check_sample_rate(cls, value: int) -> int:
        if value not in SONEX_TTS_SAMPLE_RATES:
            raise ValueError(f"must be one of {SONEX_TTS_SAMPLE_RATES}")
        return value

    @model_validator(mode="after")
    def _check_llm_settings(self) -> Settings:
        if self.llm_provider == "openai_compatible" and not self.llm_base_url:
            raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible")
        if self.environment == "production" and "*" in self.cors_allow_origins:
            raise ValueError(
                "CORS_ALLOW_ORIGINS=* is not allowed when ENVIRONMENT=production; list the "
                "exact frontend origins (for example https://my-app.streamlit.app)."
            )
        if self.environment == "production" and self.api_auth_token is None and not self.allow_unauthenticated:
            raise ValueError(
                "API_AUTH_TOKEN is required when ENVIRONMENT=production (anyone reaching the "
                "API could spend your provider credits). Set it, or set "
                "ALLOW_UNAUTHENTICATED=true if a proxy in front of the backend authenticates."
            )
        return self

    @property
    def api_docs_enabled(self) -> bool:
        if self.enable_api_docs is not None:
            return self.enable_api_docs
        return self.environment != "production"

    @property
    def max_request_bytes(self) -> int:
        """Largest accepted request body: the audio limit plus room for form fields."""
        return self.max_audio_bytes + 256 * 1024

    def load_system_prompt(self) -> str:
        """``SYSTEM_PROMPT``, else the prompt file, else the built-in default."""
        if self.system_prompt:
            return self.system_prompt
        path = Path(self.system_prompt_path)
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            logger.warning("System prompt file %s not found; using the built-in prompt.", path)
            return DEFAULT_SYSTEM_PROMPT
        return text or DEFAULT_SYSTEM_PROMPT

    @property
    def web_search_enabled(self) -> bool:
        return self.web_search_mode != "off" and self.groq_api_key is not None

    @property
    def sonex_configured(self) -> bool:
        """Whether a Sonex Labs API key is available."""
        return self.sonex_api_key is not None

    @property
    def resolved_llm_base_url(self) -> str | None:
        """Base URL for the chat-completions API of the configured LLM provider."""
        if self.llm_provider == "sonex":
            return f"{self.sonex_base_url.rstrip('/')}/v1"
        return self.llm_base_url

    @property
    def resolved_llm_api_key(self) -> SecretStr | None:
        """API key for the configured LLM provider.

        ``LLM_API_KEY`` always wins. For ``LLM_PROVIDER=sonex`` it falls back to
        ``SONEX_API_KEY`` so one key is enough for the whole Sonex stack.
        """
        if self.llm_api_key is not None:
            return self.llm_api_key
        if self.llm_provider == "sonex":
            return self.sonex_api_key
        return None


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
