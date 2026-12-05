"""Request and response models for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.conversation.models import CONVERSATION_ID_PATTERN
from app.core.config import SONEX_TTS_MAX_CHARS
from app.pipeline.metadata import LanguageMetadata, PipelineMetadata, StageError

LanguageChoice = Literal["auto", "hi", "en", "hinglish"]
OutputFormat = Literal["wav", "mp3", "ogg", "opus"]


# --- System -------------------------------------------------------------------------------
class ServiceStatus(BaseModel):
    stt: str | None
    tts: str | None
    llm: str | None
    web_search: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    services: ServiceStatus
    auth_required: bool


class ReadinessResponse(BaseModel):
    status: str = Field(description="ready or not_ready")
    checks: dict[str, str] = Field(description="Each dependency: ok, disabled or failed")


# --- Transcription ------------------------------------------------------------------------
class LanguageOut(BaseModel):
    code: str = Field(description="hi, en, hinglish or unknown")
    confidence: float


class TranscriptionLanguageOut(LanguageOut):
    source: str = Field(
        description="'heuristic': detected by this service from the transcript. "
        "'provider': reported by the STT provider (Valmiki currently reports none)."
    )
    provider_language: str | None = None


class TranscriptionLatencyOut(BaseModel):
    api_ms: float | None = Field(description="Round-trip of the successful Valmiki request.")
    total_ms: float | None = Field(description="Including retries and backoff.")
    attempts: int
    real_time_factor: float | None = None


class TranscriptionAudioOut(BaseModel):
    filename: str
    format: str
    size_bytes: int


class TranscriptionResponse(BaseModel):
    text: str
    speech_detected: bool
    language: TranscriptionLanguageOut
    duration_seconds: float
    model: str
    provider: str
    provider_request_id: str | None = None
    seconds_billed: float | None = None
    latency: TranscriptionLatencyOut
    audio: TranscriptionAudioOut
    provider_metadata: dict[str, object] = Field(
        default_factory=dict, description="Undocumented fields returned by the provider, verbatim."
    )


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=SONEX_TTS_MAX_CHARS)
    voice_id: str | None = Field(default=None, max_length=128)


# --- Conversations ------------------------------------------------------------------------
class ConversationCreate(BaseModel):
    conversation_id: str | None = Field(default=None, pattern=CONVERSATION_ID_PATTERN)
    language: LanguageChoice | None = Field(
        default=None, description="Reply language for this conversation; auto follows the user."
    )
    system_prompt: str | None = Field(
        default=None, max_length=4000, description="Replaces the default system prompt."
    )


class ConversationUpdate(BaseModel):
    language: LanguageChoice | None = None
    title: str | None = Field(default=None, min_length=1, max_length=80)
    system_prompt: str | None = Field(default=None, max_length=4000)


class ConversationOut(BaseModel):
    conversation_id: str
    title: str | None
    created_at: datetime
    updated_at: datetime
    preferred_language: str | None
    custom_system_prompt: bool
    turn_count: int


class TurnOut(BaseModel):
    turn_id: str
    role: str
    content: str
    language: str | None = None
    created_at: datetime
    request_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationDetail(ConversationOut):
    turns: list[TurnOut]


class ClearResponse(BaseModel):
    conversation_id: str
    turns_removed: int


# --- Turns --------------------------------------------------------------------------------
class TurnOptions(BaseModel):
    conversation_id: str | None = Field(default=None, pattern=CONVERSATION_ID_PATTERN)
    language: LanguageChoice | None = Field(
        default=None,
        description="Reply language: hi/en/hinglish (remembered for the conversation), "
        "auto (follow the user) or omitted (keep the conversation's setting).",
    )
    voice_id: str | None = Field(default=None, max_length=64)
    synthesize: bool = True
    include_audio_base64: bool = Field(
        default=False, description="Embed the reply audio in the JSON (otherwise use audio.url)."
    )
    output_format: OutputFormat | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


class ChatRequest(TurnOptions):
    text: str = Field(min_length=1, max_length=4000)


class TurnVoiceOut(BaseModel):
    id: str | None
    name: str | None
    source: str
    accent_note: str | None = None


class TurnAudioOut(BaseModel):
    audio_id: str | None
    url: str | None = Field(description="Temporary download URL; expires at expires_at.")
    expires_at: datetime | None
    content_type: str
    format: str
    duration_seconds: float | None = None
    voice: TurnVoiceOut
    base64: str | None = None


class TurnResponse(BaseModel):
    request_id: str = Field(description="Unique ID of this turn.")
    conversation_id: str | None
    status: Literal["completed", "partial", "failed"] = Field(
        description="completed: text and audio. partial: reply text, but speech failed. "
        "failed: the reply could not be generated; the transcript is still returned."
    )
    transcript: str
    reply_text: str | None
    language: LanguageMetadata
    audio: TurnAudioOut | None = None
    errors: list[StageError] = Field(default_factory=list)
    metadata: PipelineMetadata


# --- Voices / errors ----------------------------------------------------------------------
class VoiceOut(BaseModel):
    id: str
    name: str
    language: str | None = None
    gender: str | None = None
    type: str | None = None
    preview_url: str | None = None
    tags: list[str] = []


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody
