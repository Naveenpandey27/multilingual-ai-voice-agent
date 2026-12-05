"""Conversation data model."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

TurnRole = Literal["user", "assistant"]

CONVERSATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_CONVERSATION_ID = re.compile(CONVERSATION_ID_PATTERN)
TITLE_MAX_CHARS = 60


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    """A random 128-bit identifier as 32 hex characters."""
    return uuid.uuid4().hex


def is_valid_conversation_id(value: str) -> bool:
    return bool(_CONVERSATION_ID.fullmatch(value))


@dataclass(frozen=True, slots=True)
class Turn:
    """One utterance in a conversation.

    ``metadata`` holds non-content details (latencies, audio ID, token usage, ...). It
    must never contain secrets or raw audio.
    """

    role: TurnRole
    content: str
    language: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    turn_id: str = field(default_factory=new_id)
    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Conversation:
    """A conversation (session) and its settings. Turns are stored separately."""

    conversation_id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    title: str | None = None
    # Reply language chosen by the user (hi / en / hinglish); None = follow the user.
    preferred_language: str | None = None
    # Replaces the default system prompt for this conversation only.
    system_prompt: str | None = None
    turn_count: int = 0


def title_from(text: str) -> str:
    """A short title made from the first user message."""
    text = " ".join(text.split())
    return text if len(text) <= TITLE_MAX_CHARS else text[: TITLE_MAX_CHARS - 1].rstrip() + "…"
