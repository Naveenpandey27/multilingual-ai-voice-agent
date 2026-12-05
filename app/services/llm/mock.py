"""Offline LLM stand-in for local development, demos without credits, and tests."""

from __future__ import annotations

from collections.abc import Sequence

from app.services.llm.base import ChatMessage, LLMProvider, LLMResponse


class EchoLLM(LLMProvider):
    """Deterministic provider that echoes the last user message.

    Select it with ``LLM_PROVIDER=mock`` to exercise the full pipeline without spending
    LLM tokens.
    """

    name = "mock-echo"

    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        """Return a short acknowledgement of the latest user message."""
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        is_hindi = any("ऀ" <= ch <= "ॿ" for ch in last_user)
        prefix = "आपने कहा" if is_hindi else "You said"
        return LLMResponse(text=f"{prefix}: {last_user}", model="echo", provider=self.name)
