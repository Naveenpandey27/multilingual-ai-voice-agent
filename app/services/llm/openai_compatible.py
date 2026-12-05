"""Adapter for any OpenAI-compatible ``/chat/completions`` endpoint.

Sonex Labs' Vyas model is documented as OpenAI-compatible
(``POST https://api.sonexlabs.com/v1/chat/completions``, model ``vyas``), so the same
adapter serves Vyas and other OpenAI-compatible providers. Only the base URL, key and
model name change.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, ValidationError

from app.core.errors import ProviderError
from app.services.http import RetryPolicy, Sleep, send_with_retries, provider_request_id
from app.services.llm.base import ChatMessage, LLMProvider, LLMResponse

logger = logging.getLogger(__name__)

COMPLETIONS_PATH = "/chat/completions"


class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class _ChatCompletion(BaseModel):
    id: str | None = None
    model: str | None = None
    choices: list[_Choice]
    usage: _Usage | None = None


class OpenAICompatibleLLM(LLMProvider):
    """Chat completions over the OpenAI wire format."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        provider_name: str,
        temperature: float = 0.7,
        max_tokens: int = 300,
        retry_policy: RetryPolicy | None = None,
        sleep: Sleep = asyncio.sleep,
        extra_body: dict[str, object] | None = None,
    ) -> None:
        """
        Args:
            client: HTTP client whose base URL ends at the API version (e.g. ``.../v1``).
            model: Model identifier, e.g. ``vyas``.
            provider_name: Human-readable name used in logs and errors.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the reply (short replies suit voice).
            retry_policy: Backoff settings for retryable failures.
            sleep: Injected for tests so retries do not actually wait.
            extra_body: Additional documented request fields for this provider, for
                example Groq's ``tools=[{"type": "browser_search"}]``.
        """
        self._client = client
        self._model = model
        self.name = provider_name
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._extra_body = dict(extra_body or {})

    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        """Request a non-streaming completion and return its text."""
        response = await send_with_retries(
            self._client,
            "POST",
            COMPLETIONS_PATH,
            provider=self.name,
            policy=self._policy,
            sleep=self._sleep,
            json={
                "model": self._model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
                **self._extra_body,
            },
        )
        try:
            completion = _ChatCompletion.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise ProviderError(
                f"{self.name} returned an unexpected response.", provider=self.name
            ) from exc

        if not completion.choices or not (completion.choices[0].message.content or "").strip():
            raise ProviderError(f"{self.name} returned an empty reply.", provider=self.name)

        choice = completion.choices[0]
        usage = completion.usage or _Usage()
        logger.info(
            "LLM reply from %s (finish=%s, prompt_tokens=%s, completion_tokens=%s)",
            completion.model or self._model,
            choice.finish_reason,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        return LLMResponse(
            text=(choice.message.content or "").strip(),
            model=completion.model or self._model,
            provider=self.name,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens
            if usage.total_tokens is not None
            else (
                usage.prompt_tokens + usage.completion_tokens
                if usage.prompt_tokens is not None and usage.completion_tokens is not None
                else None
            ),
            request_id=provider_request_id(response) or completion.id,
        )
