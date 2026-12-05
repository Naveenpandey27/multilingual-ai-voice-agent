"""Conversation sessions and full voice/text turns."""

from __future__ import annotations

import base64
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Path, Query, Request, Response, UploadFile, status

from app.api.dependencies import AgentDep, SettingsDep
from app.api.routes import read_audio_upload
from app.api.schemas import (
    ChatRequest,
    ClearResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    ConversationUpdate,
    ErrorResponse,
    LanguageChoice,
    OutputFormat,
    TurnAudioOut,
    TurnOut,
    TurnResponse,
    TurnVoiceOut,
)
from app.api.security import RateLimited, cancel_on_disconnect, require_api_token
from app.conversation.models import CONVERSATION_ID_PATTERN, Conversation, Turn
from app.pipeline.voice_agent import TurnResult
from app.services.tts.base import SynthesisOptions

router = APIRouter(
    prefix="/api/v1",
    responses={"default": {"model": ErrorResponse}},
    dependencies=[Depends(require_api_token)],
)

ConversationIdPath = Annotated[str, Path(pattern=CONVERSATION_ID_PATTERN)]


def _conversation_out(c: Conversation) -> ConversationOut:
    return ConversationOut(
        conversation_id=c.conversation_id,
        title=c.title,
        created_at=c.created_at,
        updated_at=c.updated_at,
        preferred_language=c.preferred_language,
        custom_system_prompt=bool(c.system_prompt),
        turn_count=c.turn_count,
    )


def _turn_out(t: Turn) -> TurnOut:
    return TurnOut(
        turn_id=t.turn_id,
        role=t.role,
        content=t.content,
        language=t.language,
        created_at=t.created_at,
        request_id=t.request_id,
        metadata=t.metadata,
    )


def turn_response(request: Request, result: TurnResult, *, include_base64: bool) -> TurnResponse:
    """Serialize a pipeline result."""
    audio = None
    if result.speech is not None:
        r, stored, voice = result.speech.result, result.speech.stored, result.speech.voice
        audio = TurnAudioOut(
            audio_id=stored.audio_id if stored else None,
            url=str(request.url_for("get_tts_audio", audio_id=stored.audio_id)) if stored else None,
            expires_at=stored.expires_at if stored else None,
            content_type=r.content_type,
            format=r.output_format,
            duration_seconds=r.duration_seconds,
            voice=TurnVoiceOut(
                id=voice.voice_id,
                name=voice.voice.name if voice.voice else None,
                source=voice.source,
                accent_note=voice.accent_note,
            ),
            base64=base64.b64encode(r.audio).decode("ascii") if include_base64 else None,
        )
    return TurnResponse(
        request_id=result.request_id,
        conversation_id=result.conversation_id,
        status=result.metadata.status,
        transcript=result.transcript,
        reply_text=result.reply_text,
        language=result.metadata.language,
        audio=audio,
        errors=result.metadata.errors,
        metadata=result.metadata,
    )


def _options(output_format: str | None, speed: float | None) -> SynthesisOptions | None:
    if output_format is None and speed is None:
        return None
    return SynthesisOptions(output_format=output_format, speed=speed)


# --- Sessions -----------------------------------------------------------------------------
@router.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    tags=["conversations"],
)
async def create_conversation(agent: AgentDep, body: ConversationCreate) -> ConversationOut:
    """Start a conversation (optionally with a reply language and a custom system prompt)."""
    memory = agent.conversations.memory
    conversation = await memory.create(
        body.conversation_id,
        preferred_language=None if body.language in (None, "auto") else body.language,
        system_prompt=body.system_prompt,
    )
    return _conversation_out(conversation)


@router.get("/conversations", response_model=list[ConversationOut], tags=["conversations"])
async def list_conversations(
    agent: AgentDep, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> list[ConversationOut]:
    """Conversations, most recently active first."""
    return [_conversation_out(c) for c in await agent.conversations.memory.list(limit)]


@router.get(
    "/conversations/{conversation_id}", response_model=ConversationDetail, tags=["conversations"]
)
async def get_conversation(agent: AgentDep, conversation_id: ConversationIdPath) -> ConversationDetail:
    """A conversation with all of its turns."""
    memory = agent.conversations.memory
    conversation = await memory.get(conversation_id)
    turns = await memory.turns(conversation_id)
    return ConversationDetail(
        **_conversation_out(conversation).model_dump(), turns=[_turn_out(t) for t in turns]
    )


@router.patch(
    "/conversations/{conversation_id}", response_model=ConversationOut, tags=["conversations"]
)
async def update_conversation(
    agent: AgentDep, conversation_id: ConversationIdPath, body: ConversationUpdate
) -> ConversationOut:
    """Change the reply language, title or system prompt."""
    memory = agent.conversations.memory
    conversation = await memory.get(conversation_id)
    changes = body.model_dump(exclude_unset=True)
    if "language" in changes:
        await agent.conversations.apply_language_choice(conversation, changes.pop("language") or "auto")
    if changes:
        await memory.update(conversation, **changes)
    return _conversation_out(conversation)


@router.delete(
    "/conversations/{conversation_id}/turns", response_model=ClearResponse, tags=["conversations"]
)
async def clear_conversation(agent: AgentDep, conversation_id: ConversationIdPath) -> ClearResponse:
    """Clear the history but keep the conversation and its settings."""
    removed = await agent.conversations.memory.clear(conversation_id)
    return ClearResponse(conversation_id=conversation_id, turns_removed=removed)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["conversations"],
)
async def delete_conversation(agent: AgentDep, conversation_id: ConversationIdPath) -> Response:
    """Delete a conversation and everything said in it."""
    await agent.conversations.memory.delete(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Turns --------------------------------------------------------------------------------
@router.post(
    "/voice-turn",
    response_model=TurnResponse,
    tags=["pipeline"],
    dependencies=[RateLimited],
    responses={
        400: {"model": ErrorResponse, "description": "Empty or corrupt audio"},
        413: {"model": ErrorResponse, "description": "Audio over 10 MB / 10 minutes"},
        415: {"model": ErrorResponse, "description": "Unsupported audio format"},
        422: {"model": ErrorResponse, "description": "No speech detected, or invalid options"},
        429: {"model": ErrorResponse, "description": "Rate limit (ours or the provider's)"},
        503: {"model": ErrorResponse, "description": "Speech-to-text unavailable or not configured"},
    },
)
async def voice_turn(
    request: Request,
    agent: AgentDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="Recorded or uploaded speech, max 10 MB")],
    conversation_id: Annotated[str | None, Form(pattern=CONVERSATION_ID_PATTERN)] = None,
    language: Annotated[LanguageChoice | None, Form()] = None,
    voice_id: Annotated[str | None, Form(max_length=64)] = None,
    synthesize: Annotated[bool, Form()] = True,
    include_audio_base64: Annotated[bool, Form()] = False,
    output_format: Annotated[OutputFormat | None, Form()] = None,
    speed: Annotated[float | None, Form(ge=0.5, le=2.0)] = None,
) -> TurnResponse:
    """Full spoken turn (upload-and-wait, not streaming):
    validate → Valmiki → language → LLM → Pāṇini.

    Returns HTTP 200 whenever a transcript was produced. Check ``status``: if the reply
    or the speech failed, ``errors`` says why and the transcript (and reply text, if
    any) is still included. Retry a failed reply with ``POST /api/v1/chat`` using the
    transcript, which avoids paying for transcription again.
    """
    started = time.perf_counter()
    audio = await read_audio_upload(file, settings)
    validation_ms = round((time.perf_counter() - started) * 1000, 1)
    result = await cancel_on_disconnect(
        request,
        agent.voice_turn(
            audio,
            conversation_id=conversation_id,
            language=language,
            voice_id=voice_id,
            synthesize=synthesize,
            options=_options(output_format, speed),
            validation_ms=validation_ms,
        ),
    )
    return turn_response(request, result, include_base64=include_audio_base64)


@router.post("/chat", response_model=TurnResponse, tags=["pipeline"], dependencies=[RateLimited])
async def chat(request: Request, agent: AgentDep, body: ChatRequest) -> TurnResponse:
    """Typed turn: text → LLM → Pāṇini. Same response shape as ``/voice-turn``."""
    result = await cancel_on_disconnect(
        request,
        agent.text_turn(
            body.text,
            conversation_id=body.conversation_id,
            language=body.language,
            voice_id=body.voice_id,
            synthesize=body.synthesize,
            options=_options(body.output_format, body.speed),
        ),
    )
    return turn_response(request, result, include_base64=body.include_audio_base64)
