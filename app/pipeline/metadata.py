"""Structured metadata for one pipeline turn.

The same model is returned to API clients (``metadata`` in a turn response) and
appended to the pipeline log (``PIPELINE_LOG_PATH``), which the evaluation framework
reads for failure rates, latency and usage. It holds no transcript, reply text, audio or
secrets: only sizes, timings, languages, usage and errors.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.conversation.models import new_id
from app.core.errors import ProviderError, VoiceAgentError

StageName = Literal["validation", "transcription", "llm", "tts"]
StageStatus = Literal["ok", "error", "skipped"]
TurnStatus = Literal["completed", "partial", "failed"]


class StageMetadata(BaseModel):
    status: StageStatus
    latency_ms: float | None = Field(
        default=None, description="Wall-clock time of the stage in this backend."
    )
    provider_latency_ms: float | None = Field(
        default=None, description="Round trip of the provider's successful request, if any."
    )
    attempts: int | None = None


class StageError(BaseModel):
    stage: StageName
    code: str
    message: str
    provider: str | None = None
    upstream_status: int | None = None
    retryable: bool = False

    @classmethod
    def from_exception(cls, stage: StageName, exc: VoiceAgentError) -> StageError:
        provider = exc if isinstance(exc, ProviderError) else None
        return cls(
            stage=stage,
            code=exc.code,
            message=exc.message,
            provider=provider.provider if provider else None,
            upstream_status=provider.upstream_status if provider else None,
            # Only provider outages/rate limits go away by retrying; configuration doesn't.
            retryable=provider is not None and exc.status_code in (429, 503),
        )


class LanguageMetadata(BaseModel):
    utterance: str | None = Field(default=None, description="Language the user spoke/typed.")
    reply: str | None = Field(default=None, description="Language the assistant answered in.")
    source: str | None = Field(
        default=None,
        description="Why that reply language: explicit_request, preference, provider, "
        "detected, conversation or default.",
    )
    script: str | None = None
    provider_reported: str | None = Field(
        default=None, description="Language reported by the STT provider (Valmiki reports none)."
    )
    reply_consistent: bool | None = None
    notes: list[str] = Field(default_factory=list)


class UsageMetadata(BaseModel):
    """Billable units as reported by the providers (``None`` = not reported)."""

    stt_seconds_billed: float | None = None
    llm_prompt_tokens: int | None = None
    llm_completion_tokens: int | None = None
    llm_total_tokens: int | None = None
    tts_chars_billed: int | None = None
    llm_escalation_tokens: int | None = Field(
        default=None,
        description="Tokens the main model used before handing the question to web search.",
    )


class ProviderMetadata(BaseModel):
    stt: str | None = None
    stt_model: str | None = None
    stt_request_id: str | None = None
    stt_converted_from: str | None = Field(
        default=None,
        description="Original format when the upload had to be converted to WAV for Valmiki.",
    )
    llm: str | None = None
    llm_model: str | None = None
    llm_route: str | None = Field(
        default=None, description="primary (main model) or web_search (Groq browser_search)."
    )
    llm_route_reason: str | None = None
    llm_request_id: str | None = None
    tts: str | None = None
    tts_voice_id: str | None = None
    tts_request_id: str | None = None


class PipelineMetadata(BaseModel):
    """Everything measured during one turn."""

    record_id: str = Field(default_factory=new_id)
    request_id: str
    conversation_id: str | None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source: Literal["voice", "text"]
    status: TurnStatus
    processing: Literal["upload_and_wait"] = Field(
        default="upload_and_wait",
        description="Each stage runs after the previous one finishes; this is not real-time streaming.",
    )
    stages: dict[str, StageMetadata] = Field(default_factory=dict)
    total_ms: float | None = None
    language: LanguageMetadata = Field(default_factory=LanguageMetadata)
    input_audio_seconds: float | None = None
    output_audio_seconds: float | None = None
    transcript_chars: int | None = None
    reply_chars: int | None = None
    usage: UsageMetadata = Field(default_factory=UsageMetadata)
    providers: ProviderMetadata = Field(default_factory=ProviderMetadata)
    errors: list[StageError] = Field(default_factory=list)
