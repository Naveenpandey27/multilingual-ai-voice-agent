"""Text-to-speech endpoints (Sonex Pāṇini)."""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.api.dependencies import AgentDep
from app.api.schemas import ErrorResponse
from app.api.security import RateLimited, require_api_token
from app.core.errors import ConfigurationError
from app.language.detector import Language
from app.services.tts.base import SynthesisOptions
from app.speech.generator import SpeechGenerator
from app.speech.records import TtsGenerationRecord
from app.speech.voices import LANGUAGE_NAMES

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/tts",
    tags=["text-to-speech"],
    responses={"default": {"model": ErrorResponse}},
    dependencies=[Depends(require_api_token)],
)

OutputFormat = Literal["wav", "mp3", "ogg", "opus", "mulaw"]
SampleRate = Literal[8000, 16000, 22050, 24000, 44100, 48000]


def get_speech(agent: AgentDep) -> SpeechGenerator:
    if agent.speech is None:
        raise ConfigurationError("Text-to-speech is not configured (SONEX_API_KEY).")
    return agent.speech


SpeechDep = Annotated[SpeechGenerator, Depends(get_speech)]


# --- Schemas ------------------------------------------------------------------------------
class TtsOptionsIn(BaseModel):
    language: str | None = Field(
        default="auto", max_length=16, description="hi, en, hinglish, or auto (detect)"
    )
    voice_id: str | None = Field(default=None, max_length=64, description="From GET /api/v1/tts/voices")
    output_format: OutputFormat | None = Field(default=None, description="Default from settings")
    sample_rate: SampleRate | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)

    def synthesis_options(self) -> SynthesisOptions:
        return SynthesisOptions(self.output_format, self.sample_rate, self.speed)


class TtsRequest(TtsOptionsIn):
    text: str = Field(min_length=1, max_length=20000, description="Text to speak (max 20,000 chars)")
    include_audio_base64: bool = Field(
        default=False, description="Also embed the audio in the response"
    )


class TtsStreamRequest(TtsOptionsIn):
    text: str = Field(min_length=1, max_length=20000)


class TtsVoiceOut(BaseModel):
    id: str | None
    name: str | None = None
    native_language: str | None = None
    source: str = Field(description="requested | language_default | fallback | provider_default")
    accent_note: str | None = None
    provider_fallback: bool = Field(description="Pāṇini did not recognise the voice and used its default")


class TtsResponse(BaseModel):
    audio_id: str | None
    audio_url: str | None = Field(description="Temporary; expires at expires_at")
    expires_at: datetime | None
    content_type: str
    format: str
    sample_rate: int | None
    size_bytes: int
    duration_seconds: float | None = Field(description="Known for WAV output only")
    language: dict[str, str]
    voice: TtsVoiceOut
    chars: int
    chars_billed: int | None
    latency: dict[str, float | int | None]
    provider: dict[str, str | None]
    record_id: str | None
    audio_base64: str | None = None


class VoiceOptionOut(BaseModel):
    id: str
    name: str
    native_language: str | None
    gender: str | None
    type: str | None
    tags: list[str]
    preview_url: str | None
    native_for: list[str] = Field(description="Text languages this voice speaks natively")
    default_for: list[str] = Field(description="Text languages that use this voice by default")


class TtsConfigOut(BaseModel):
    supported_languages: list[dict[str, str]]
    default_voices: dict[str, str]
    max_chars: int


# --- Endpoints ----------------------------------------------------------------------------
@router.post("", response_model=TtsResponse, dependencies=[RateLimited])
async def synthesize_speech(request: Request, speech: SpeechDep, body: TtsRequest) -> TtsResponse:
    """Generate speech for assistant text.

    The language is detected from the text unless given. The voice is chosen per
    language from ``config/voices.json`` unless ``voice_id`` is set. Text over 5,000
    characters is synthesized via Pāṇini's stream endpoint and returned as WAV.
    The audio is kept temporarily and served from ``audio_url`` until ``expires_at``.
    """
    generated = await speech.generate(
        body.text,
        language=body.language,
        voice_id=body.voice_id,
        options=body.synthesis_options(),
        context="api",
    )
    r, choice, stored = generated.result, generated.voice, generated.stored
    return TtsResponse(
        audio_id=stored.audio_id if stored else None,
        audio_url=str(request.url_for("get_tts_audio", audio_id=stored.audio_id)) if stored else None,
        expires_at=stored.expires_at if stored else None,
        content_type=r.content_type,
        format=r.output_format,
        sample_rate=r.sample_rate,
        size_bytes=len(r.audio),
        duration_seconds=r.duration_seconds,
        language={"code": generated.language.value, "source": generated.language_source},
        voice=TtsVoiceOut(
            id=choice.voice_id,
            name=choice.voice.name if choice.voice else None,
            native_language=choice.voice.language if choice.voice else None,
            source=choice.source,
            accent_note=choice.accent_note,
            provider_fallback=r.voice_fallback,
        ),
        chars=len(generated.spoken_text),
        chars_billed=r.chars_billed,
        latency={"api_ms": r.latency_ms, "total_ms": r.total_latency_ms, "attempts": r.attempts},
        provider={"name": r.provider, "endpoint": r.endpoint, "request_id": r.request_id},
        record_id=generated.record_id,
        audio_base64=base64.b64encode(r.audio).decode("ascii") if body.include_audio_base64 else None,
    )


@router.get("/audio/{audio_id}", name="get_tts_audio", response_class=FileResponse)
async def get_tts_audio(speech: SpeechDep, audio_id: str) -> FileResponse:
    """Download generated audio. IDs are random and expire (default 15 minutes)."""
    if speech.store is None:
        raise ConfigurationError("Audio storage is not configured.")
    stored = await speech.store.get(audio_id)
    return FileResponse(
        stored.path,
        media_type=stored.content_type,
        filename=stored.filename,
        content_disposition_type="inline",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.post("/stream", response_class=StreamingResponse, dependencies=[RateLimited])
async def stream_speech(speech: SpeechDep, body: TtsStreamRequest) -> StreamingResponse:
    """Stream speech as it is synthesized (WAV header, then PCM), sentence by sentence.

    Lowest time-to-first-audio. Format is always WAV; ``output_format`` is ignored
    as documented by Sonex.
    """
    started = time.perf_counter()
    stream, language, choice = await speech.open_stream(
        body.text, language=body.language, voice_id=body.voice_id, options=body.synthesis_options()
    )

    async def relay() -> AsyncIterator[bytes]:
        first_chunk_ms = None
        size = 0
        try:
            async for chunk in stream.chunks:
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - started) * 1000
                size += len(chunk)
                yield chunk
        finally:
            await stream.aclose()
            logger.info(
                "Streamed speech: lang=%s voice=%s %d bytes, first audio %.0f ms, total %.0f ms",
                language.value,
                choice.voice_id or "default",
                size,
                first_chunk_ms or -1,
                (time.perf_counter() - started) * 1000,
            )

    headers = {
        "Cache-Control": "no-store",
        "X-Language": language.value,
        "X-Voice-Id": choice.voice_id or "",
        "X-Voice-Fallback": str(stream.voice_fallback).lower(),
    }
    if stream.request_id:
        headers["X-Provider-Request-Id"] = stream.request_id
    return StreamingResponse(relay(), media_type="audio/wav", headers=headers)


@router.get("/voices", response_model=list[VoiceOptionOut])
async def list_tts_voices(
    speech: SpeechDep,
    language: Annotated[str | None, Query(description="Only voices native for hi, en or hinglish")] = None,
    refresh: bool = False,
) -> list[VoiceOptionOut]:
    """Voices with the text languages each one speaks natively.

    Any voice can read any supported language, but with its own accent, so prefer
    voices whose ``native_for`` includes your text language.
    """
    selector = speech.voices
    voices = await selector.catalog.voices(refresh=refresh)
    supported = selector.config.supported_languages
    defaults = selector.config.default_voices
    wanted = speech.resolve_language("", language)[0] if language and language != "auto" else None
    result = []
    for voice in voices:
        native_for = [lang.value for lang in supported if selector.is_native(voice, lang)]
        if wanted is not None and wanted.value not in native_for:
            continue
        result.append(
            VoiceOptionOut(
                id=voice.id,
                name=voice.name,
                native_language=voice.language,
                gender=voice.gender,
                type=voice.type,
                tags=voice.tags,
                preview_url=voice.preview_url,
                native_for=native_for,
                default_for=[lang.value for lang, vid in defaults.items() if vid == voice.id],
            )
        )
    return result


@router.get("/config", response_model=TtsConfigOut)
async def tts_config(speech: SpeechDep) -> TtsConfigOut:
    """Supported languages and default voices (from config/voices.json)."""
    config = speech.voices.config
    return TtsConfigOut(
        supported_languages=[
            {"code": lang.value, "name": LANGUAGE_NAMES[lang]} for lang in config.supported_languages
        ],
        default_voices={lang.value: vid for lang, vid in config.default_voices.items()},
        max_chars=speech.tts.max_chars,
    )


@router.get("/generations", response_model=list[TtsGenerationRecord])
async def list_generations(
    speech: SpeechDep,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    status: Literal["ok", "error"] | None = None,
    language: Language | None = None,
) -> list[TtsGenerationRecord]:
    """Metadata of recent generations (latency, voice, language, sizes, errors)."""
    if speech.log is None:
        return []
    return await speech.log.read(
        where=lambda r: (status is None or r.status == status)
        and (language is None or r.language.code == language.value),
        limit=limit,
    )
