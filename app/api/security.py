"""Access control, abuse protection and request cancellation for the API."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
from collections.abc import Awaitable
from typing import Annotated, TypeVar

from fastapi import Depends, Request

from app.api.dependencies import get_container
from app.container import ServiceContainer
from app.core.errors import UnauthorizedError, VoiceAgentError

T = TypeVar("T")


# --- Authentication -----------------------------------------------------------------------
def require_api_token(
    request: Request, container: Annotated[ServiceContainer, Depends(get_container)]
) -> None:
    """Enforce ``Authorization: Bearer <API_AUTH_TOKEN>`` when a token is configured."""
    expected = container.settings.api_auth_token
    if expected is None:
        return
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    # Constant-time comparison so the token cannot be guessed from response timing.
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        supplied.encode(), expected.get_secret_value().encode()
    ):
        raise UnauthorizedError("Missing or invalid API token.")


# --- Rate limiting ------------------------------------------------------------------------
def client_key(request: Request) -> str:
    """Rate-limit key: the client address.

    Never derived from request headers: without a configured token any
    ``Authorization`` value is accepted, so a client could rotate it to get a fresh
    limit on every request. Behind a reverse proxy, run uvicorn with
    ``--proxy-headers --forwarded-allow-ips <proxy address>`` so this is the real client.
    """
    return f"ip:{request.client.host if request.client else 'unknown'}"


def rate_limit(
    request: Request, container: Annotated[ServiceContainer, Depends(get_container)]
) -> None:
    """Dependency for endpoints that spend provider credits."""
    container.rate_limiter.check(client_key(request))


RateLimited = Depends(rate_limit)


# --- Cancellation -------------------------------------------------------------------------
class ClientDisconnectedError(VoiceAgentError):
    status_code = 499
    code = "client_closed_request"


async def cancel_on_disconnect(request: Request, work: Awaitable[T], poll_seconds: float = 0.5) -> T:
    """Run ``work`` but cancel it if the client disconnects first.

    Stops spending LLM tokens and TTS characters on answers nobody will receive. A
    provider request already in flight is abandoned; whether the provider still bills
    it is up to the provider.
    """
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_seconds)
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise ClientDisconnectedError("The client disconnected; processing was cancelled.")
    finally:
        if not task.done():
            task.cancel()
