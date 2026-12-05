"""LLM provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One message in a chat-completion prompt."""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Provider-neutral completion output."""

    text: str
    model: str
    provider: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    request_id: str | None = None


class LLMProvider(ABC):
    """Generates the assistant's next reply from a conversation."""

    name: str = "llm"

    @abstractmethod
    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        """Return the next assistant message for ``messages``.

        Raises:
            ProviderError: the provider failed after retries or returned no content.
        """
