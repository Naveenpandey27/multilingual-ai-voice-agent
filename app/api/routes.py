"""API endpoints."""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, File, Response, UploadFile
from fastapi.responses import JSONResponse

from app import __version__
from app.api.dependencies import AgentDep, SettingsDep
from app.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ReadinessResponse,
    ServiceStatus,
    SynthesizeRequest,
    TranscriptionAudioOut,
    TranscriptionLanguageOut,
    TranscriptionLatencyOut,
    TranscriptionResponse,
    VoiceOut,
)
from app.api.security import RateLimited, require_api_token
from app.audio.validation import AudioInput, validate_audio
from app.core.config import Settings
from app.services.llm.router import WebSearchRouter

router = APIRouter()
api = APIRouter(
    prefix="/api/v1",
    responses={"default": {"model": ErrorResponse}},
    dependencies=[Depends(require_api_token)],
)


async def read_audio_upload(file: UploadFile, settings: Settings) -> AudioInput:
    """Read and validate an uploaded audio file."""
    # Read at most one byte past the limit so oversized uploads are rejected
    # without buffering the whole body.
    data = await file.read(settings.max_audio_bytes + 1)
    return validate_audio(
        data,
        filename=file.filename,
        max_bytes=settings.max_audio_bytes,
        max_seconds=settings.max_audio_seconds,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(agent: AgentDep, settings: SettingsDep) -> HealthResponse:
    """Liveness check that also reports which providers are configured."""
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=settings.environment,
        services=ServiceStatus(
            stt=agent.stt.name if agent.stt else None,
            tts=agent.tts.name if agent.tts else None,
            llm=agent.llm.name if agent.llm else None,
            web_search=agent.llm.web.name
            if isinstance(agent.llm, WebSearchRouter) and agent.llm.mode != "off"
            else None,
        ),
        auth_required=settings.api_auth_token is not None,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
    tags=["system"],
)
async def ready(agent: AgentDep) -> JSONResponse:
    """Readiness check for load balancers and orchestrators.

    Ready means this instance can serve turns: the conversation store answers and the
    temporary audio folder is writable. Missing provider keys are reported as
    ``disabled`` but do not fail readiness (those stages answer 503, which a restart
    would not fix). Never calls a paid provider.
    """
    checks: dict[str, str] = {}
    try:
        await asyncio.wait_for(agent.conversations.memory.list(limit=1), timeout=2)
        checks["conversation_store"] = "ok"
    except Exception:  # noqa: BLE001 - any failure means not ready
        checks["conversation_store"] = "failed"
    store = agent.speech.store if agent.speech else None
    if store is None:
        checks["audio_storage"] = "disabled"
    else:
        writable = store.directory.is_dir() and os.access(store.directory, os.W_OK)
        checks["audio_storage"] = "ok" if writable else "failed"
    checks["stt"] = "ok" if agent.stt else "disabled"
    checks["llm"] = "ok" if agent.llm else "disabled"
    checks["tts"] = "ok" if agent.tts else "disabled"
    ok = "failed" not in checks.values()
    body = ReadinessResponse(status="ready" if ok else "not_ready", checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


@api.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    tags=["speech"],
    dependencies=[RateLimited],
    responses={
        400: {"model": ErrorResponse, "description": "Empty, corrupt or unreadable audio"},
        413: {"model": ErrorResponse, "description": "Larger than 10 MB or longer than 10 min"},
        415: {"model": ErrorResponse, "description": "Unsupported audio format"},
        429: {"model": ErrorResponse, "description": "Valmiki rate limit still exceeded"},
        502: {"model": ErrorResponse, "description": "Valmiki rejected our credentials"},
        503: {"model": ErrorResponse, "description": "Valmiki unavailable/timed out, or not configured"},
    },
)
async def transcribe(
    agent: AgentDep,
    settings: SettingsDep,
    file: Annotated[
        UploadFile, File(description="WAV, MP3, FLAC, OGG/Opus, WebM, AAC or M4A; max 10 MB")
    ],
) -> TranscriptionResponse:
    """Transcribe an audio file with Sonex Valmiki.

    Valmiki detects the spoken language itself (including Hindi-English switching) but
    does not report it, so ``language`` is inferred from the transcript
    (``source: "heuristic"``). An empty ``text`` with ``speech_detected: false`` means
    no intelligible speech was found.
    """
    audio = await read_audio_upload(file, settings)
    result = await agent.transcribe(audio)
    t = result.transcription
    return TranscriptionResponse(
        text=result.text,
        speech_detected=bool(result.text),
        language=TranscriptionLanguageOut(
            code=result.language.language.value,
            confidence=result.language.confidence,
            source="provider" if t.provider_language else "heuristic",
            provider_language=t.provider_language,
        ),
        duration_seconds=t.duration_seconds,
        model=t.model,
        provider=t.provider,
        provider_request_id=t.request_id,
        seconds_billed=t.seconds_billed,
        latency=TranscriptionLatencyOut(
            api_ms=t.latency_ms,
            total_ms=t.total_latency_ms,
            attempts=t.attempts,
            real_time_factor=t.real_time_factor,
        ),
        audio=TranscriptionAudioOut(
            filename=audio.filename, format=audio.format.value, size_bytes=audio.size_bytes
        ),
        provider_metadata=t.provider_metadata,
    )


@api.post(
    "/synthesize",
    response_class=Response,
    tags=["speech"],
    dependencies=[RateLimited],
    responses={200: {"content": {"audio/mpeg": {}, "audio/wav": {}, "audio/ogg": {}}}},
)
async def synthesize(agent: AgentDep, body: SynthesizeRequest) -> Response:
    """Convert text to speech with Sonex Pāṇini and return the raw audio bytes.

    Metadata is in ``X-*`` headers. ``POST /api/v1/tts`` returns full JSON metadata.
    """
    generated = await agent.synthesize(body.text, voice_id=body.voice_id)
    result = generated.result
    return Response(
        content=result.audio,
        media_type=result.content_type,
        headers={
            "X-Language": generated.language.value,
            "X-Voice-Id": generated.voice.voice_id or "",
            "X-Voice-Fallback": str(result.voice_fallback).lower(),
            "X-Latency-Ms": f"{result.latency_ms or 0:.0f}",
            "Cache-Control": "no-store",
        },
    )


@api.get("/voices", response_model=list[VoiceOut], tags=["speech"])
async def list_voices(agent: AgentDep) -> list[VoiceOut]:
    """Voices available for synthesis."""
    return [VoiceOut(**asdict(voice)) for voice in await agent.list_voices()]


router.include_router(api)
