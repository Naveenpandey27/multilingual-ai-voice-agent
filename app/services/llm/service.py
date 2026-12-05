"""Provider-independent LLM service: timing, an overall deadline and token accounting.

``LLMService`` knows nothing about Sonex. It wraps any :class:`LLMProvider` (Sonex
Vyas, another OpenAI-compatible API, or the offline mock), which the composition root
chooses from ``LLM_PROVIDER`` / ``LLM_MODEL`` / ``LLM_API_KEY`` / ``LLM_BASE_URL``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.errors import ProviderUnavailableError
from app.services.llm.base import ChatMessage, LLMProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens as reported by the provider (``None`` when not reported)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    def as_dict(self) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class LLMResult:
    """A completed generation plus measured metadata."""

    text: str
    model: str
    provider: str
    latency_ms: float
    finish_reason: str | None
    usage: TokenUsage
    request_id: str | None = None
    # Set by WebSearchRouter: "primary" (normal model) or "web_search" (search model),
    # why that route was taken, and what the primary model spent before handing over.
    route: str = "primary"
    route_reason: str | None = None
    escalation_usage: TokenUsage | None = None
    escalation_latency_ms: float | None = None

    @property
    def truncated(self) -> bool:
        """The provider stopped because it hit the token limit."""
        return self.finish_reason == "length"


class LLMService:
    """Generates replies through a configurable provider."""

    def __init__(self, provider: LLMProvider, *, deadline_seconds: float | None = None) -> None:
        """
        Args:
            provider: The concrete LLM adapter.
            deadline_seconds: Upper bound for one generation *including* the provider's
                own retries; ``None`` relies on the provider's per-request timeouts.
        """
        self.provider = provider
        self.deadline_seconds = deadline_seconds

    @property
    def name(self) -> str:
        return self.provider.name

    async def complete(self, messages: Sequence[ChatMessage]) -> LLMResult:
        """Generate the next assistant message.

        Raises:
            ProviderError: the provider failed, returned nothing, or the deadline passed.
        """
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self.deadline_seconds):
                response = await self.provider.generate(messages)
        except TimeoutError as exc:
            raise ProviderUnavailableError(
                f"{self.name} did not answer within {self.deadline_seconds:.0f} seconds.",
                provider=self.name,
            ) from exc
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        usage = TokenUsage(
            response.prompt_tokens, response.completion_tokens, response.total_tokens
        )
        logger.info(
            "LLM %s/%s answered in %.0f ms (tokens in=%s out=%s, finish=%s)",
            response.provider,
            response.model,
            latency_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
            response.finish_reason,
        )
        return LLMResult(
            text=response.text,
            model=response.model,
            provider=response.provider,
            latency_ms=latency_ms,
            finish_reason=response.finish_reason,
            usage=usage,
            request_id=response.request_id,
        )
