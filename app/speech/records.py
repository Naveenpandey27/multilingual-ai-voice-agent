"""Metadata records for every speech generation (one JSON line each).

The spoken text is stored only as length + SHA-256 unless ``TTS_LOG_TEXT=true``; the
audio is never stored here (it lives briefly in :class:`~app.speech.storage.AudioFileStore`).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class TextMeta(BaseModel):
    chars: int
    sha256: str
    text: str | None = Field(default=None, description="Only stored when TTS_LOG_TEXT=true.")


class LanguageMeta(BaseModel):
    code: str
    source: Literal["requested", "detected"]


class VoiceMeta(BaseModel):
    id: str | None
    name: str | None = None
    native_language: str | None = None
    source: str
    accent_note: str | None = None
    provider_fallback: bool = False


class AudioMeta(BaseModel):
    audio_id: str | None = None
    format: str
    content_type: str
    sample_rate: int | None = None
    size_bytes: int
    duration_seconds: float | None = None


class ProviderMeta(BaseModel):
    name: str
    endpoint: str | None = None
    request_id: str | None = None
    chars_billed: int | None = None


class LatencyMeta(BaseModel):
    api_ms: float | None
    total_ms: float | None
    attempts: int
    chars_per_second: float | None = None


class ErrorMeta(BaseModel):
    code: str
    message: str
    upstream_status: int | None = None


class TtsGenerationRecord(BaseModel):
    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: Literal["ok", "error"]
    context: str = Field(description="What triggered it: api, voice_turn, ...")
    text: TextMeta
    language: LanguageMeta
    voice: VoiceMeta
    audio: AudioMeta | None = None
    provider: ProviderMeta | None = None
    latency: LatencyMeta | None = None
    error: ErrorMeta | None = None
