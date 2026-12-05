"""Shared async HTTP plumbing: client construction, retries and error mapping.

All provider adapters go through :func:`send_with_retries`, so timeout, retry and error
behaviour is identical across Sonex STT, Sonex TTS and the LLM.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import SecretStr

from app import __version__
from app.core.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 30.0

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff with jitter."""

    max_retries: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    def backoff(self, attempt: int) -> float:
        """Delay before retry number ``attempt`` (0-based)."""
        delay = min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))
        return delay + random.uniform(0, self.backoff_base_seconds)


@dataclass(slots=True)
class RequestStats:
    """Timing collected by :func:`send_with_retries` (filled in even when it raises).

    ``last_attempt_ms`` is the round-trip of the final attempt: for a success, this is
    the provider's real response latency. ``total_ms`` also includes failed attempts
    and backoff sleeps.
    """

    attempts: int = 0
    last_attempt_ms: float | None = None
    total_ms: float | None = None


def provider_request_id(response: httpx.Response) -> str | None:
    """The provider's request ID from ``X-Request-Id``.

    Sonex has been observed to send this header twice (once from the gateway and once
    from the service), which httpx joins with a comma. The first value is the one that
    identifies the request end to end, so only that one is kept.
    """
    for value in response.headers.get_list("x-request-id", split_commas=True):
        if value.strip():
            return value.strip()
    return None


def build_http_client(
    *,
    base_url: str,
    api_key: SecretStr | None,
    timeout_seconds: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create an ``httpx.AsyncClient`` that authenticates with a bearer token.

    The key is only ever placed in the ``Authorization`` header, never in a URL.
    ``transport`` lets tests substitute a mock transport for the network.
    """
    headers = {"User-Agent": f"multilingual-voice-agent/{__version__}"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
    return httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds)),
        transport=transport,
    )


MAX_UPSTREAM_MESSAGE_CHARS = 200


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, min(float(value), MAX_RETRY_AFTER_SECONDS))
    except ValueError:  # HTTP-date form is not used by Sonex; ignore it.
        return None


def _error_details(response: httpx.Response) -> tuple[str | None, str | None]:
    """Extract ``(code, message)`` from Sonex (``{error, message}``) or OpenAI-style errors."""
    try:
        body = response.json()
    except ValueError:
        return None, None
    if not isinstance(body, dict):
        return None, None
    error = body.get("error")
    if isinstance(error, dict):  # OpenAI shape: {"error": {"message", "type", "code"}}
        return error.get("code") or error.get("type"), error.get("message")
    if isinstance(error, str):  # Sonex shape: {"error": "...", "message": "..."}
        return error, body.get("message")
    return None, body.get("message")


def error_from_response(response: httpx.Response, provider: str) -> ProviderError:
    """Map a non-success HTTP response to the matching :class:`ProviderError` subclass."""
    status = response.status_code
    code, upstream_message = _error_details(response)
    if upstream_message is not None:  # untrusted text that reaches our clients: bound it
        upstream_message = " ".join(str(upstream_message).split())[:MAX_UPSTREAM_MESSAGE_CHARS]
    request_id = provider_request_id(response)
    detail = f": {upstream_message}" if upstream_message else ""
    kwargs: dict[str, Any] = {
        "provider": provider,
        "upstream_status": status,
        "upstream_code": code,
        "upstream_message": upstream_message,
        "request_id": request_id,
    }

    if status in (401, 403):
        return ProviderAuthError(
            f"{provider} rejected the server's credentials (HTTP {status}).", **kwargs
        )
    if status == 402:
        return ProviderQuotaError(f"{provider} account has insufficient balance.", **kwargs)
    if status == 429:
        return ProviderRateLimitError(
            f"{provider} rate limit exceeded{detail}",
            retry_after=_retry_after_seconds(response),
            **kwargs,
        )
    if status >= 500:
        return ProviderUnavailableError(
            f"{provider} is temporarily unavailable (HTTP {status}){detail}", **kwargs
        )
    return ProviderRequestError(f"{provider} rejected the request (HTTP {status}){detail}", **kwargs)


async def send_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    provider: str,
    policy: RetryPolicy,
    sleep: Sleep = asyncio.sleep,
    stats: RequestStats | None = None,
    stream: bool = False,
    **request_kwargs: Any,
) -> httpx.Response:
    """Send a request, retrying timeouts, connection errors, 429 and 5xx responses.

    ``Retry-After`` is honoured when present. Non-retryable failures (401, 402, other 4xx)
    are raised immediately. Pass ``stats`` to collect attempt count and latency.

    With ``stream=True`` the successful response is returned *unread* (the caller must
    ``aclose()`` it), and ``stats.last_attempt_ms`` is the time to response headers.
    Retries only happen before any body bytes are consumed.

    Raises:
        ProviderError: a subclass describing the final failure.
    """
    stats = stats if stats is not None else RequestStats()
    started = time.perf_counter()
    try:
        return await _send_loop(
            client, method, url, provider, policy, sleep, stats, request_kwargs, stream
        )
    finally:
        stats.total_ms = round((time.perf_counter() - started) * 1000, 1)


async def _send_loop(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    provider: str,
    policy: RetryPolicy,
    sleep: Sleep,
    stats: RequestStats,
    request_kwargs: dict[str, Any],
    stream: bool = False,
) -> httpx.Response:
    for attempt in range(policy.max_retries + 1):
        is_last = attempt == policy.max_retries
        attempt_started = time.perf_counter()
        stats.attempts = attempt + 1
        try:
            if stream:
                request = client.build_request(method, url, **request_kwargs)
                response = await client.send(request, stream=True)
                if not response.is_success:
                    await response.aread()  # so the error body can be parsed
                    await response.aclose()
            else:
                response = await client.request(method, url, **request_kwargs)
        except httpx.TimeoutException as exc:
            stats.last_attempt_ms = round((time.perf_counter() - attempt_started) * 1000, 1)
            if is_last:
                raise ProviderUnavailableError(f"{provider} timed out.", provider=provider) from exc
            reason, delay = "timeout", policy.backoff(attempt)
        except httpx.TransportError as exc:
            stats.last_attempt_ms = round((time.perf_counter() - attempt_started) * 1000, 1)
            if is_last:
                raise ProviderUnavailableError(
                    f"Could not reach {provider}.", provider=provider
                ) from exc
            reason, delay = type(exc).__name__, policy.backoff(attempt)
        else:
            stats.last_attempt_ms = round((time.perf_counter() - attempt_started) * 1000, 1)
            if response.is_success:
                return response
            if response.status_code not in RETRYABLE_STATUS_CODES or is_last:
                error = error_from_response(response, provider)
                logger.warning(
                    "%s %s failed: HTTP %s (%s) upstream_request_id=%s",
                    method,
                    url,
                    response.status_code,
                    error.upstream_code,
                    error.request_id,
                )
                raise error
            reason = f"HTTP {response.status_code}"
            delay = max(_retry_after_seconds(response) or 0.0, policy.backoff(attempt))

        logger.warning(
            "%s %s %s failed (%s); retry %d/%d in %.2fs",
            provider,
            method,
            url,
            reason,
            attempt + 1,
            policy.max_retries,
            delay,
        )
        await sleep(delay)

    raise AssertionError("unreachable")  # pragma: no cover
