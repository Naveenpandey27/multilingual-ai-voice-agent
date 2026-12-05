"""Access control, abuse protection, request limits and cancellation."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.api.security import ClientDisconnectedError, cancel_on_disconnect
from app.container import ServiceContainer
from app.core.config import Settings
from app.core.errors import RateLimitedError
from app.core.rate_limit import RateLimiter
from app.main import create_app
from app.pipeline.voice_agent import VoiceAgent


def make_client(settings: Settings, agent: VoiceAgent, **overrides) -> TestClient:
    return TestClient(create_app(container=ServiceContainer(settings=settings.model_copy(update=overrides), agent=agent)))


def test_api_token_required_when_configured(settings: Settings, agent: VoiceAgent) -> None:
    from pydantic import SecretStr

    with make_client(settings, agent, api_auth_token=SecretStr("s3cret")) as client:
        assert client.get("/health").status_code == 200  # liveness stays open
        assert client.get("/health").json()["auth_required"] is True
        denied = client.get("/api/v1/conversations")
        assert denied.status_code == 401 and denied.json()["error"]["code"] == "unauthorized"
        assert client.get("/api/v1/conversations", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = client.get("/api/v1/conversations", headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200


def test_expensive_endpoints_are_rate_limited(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent, rate_limit_per_minute=2) as client:
        body = {"text": "Hi", "synthesize": False}
        assert client.post("/api/v1/chat", json=body).status_code == 200
        assert client.post("/api/v1/chat", json=body).status_code == 200
        limited = client.post("/api/v1/chat", json=body)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limited"
        assert int(limited.headers["Retry-After"]) >= 1
        # Cheap reads are not limited.
        assert client.get("/api/v1/conversations").status_code == 200


def test_rate_limiter_window() -> None:
    limiter = RateLimiter(limit=2, window_seconds=60)
    limiter.check("a", now=0)
    limiter.check("a", now=1)
    with pytest.raises(RateLimitedError):
        limiter.check("a", now=2)
    limiter.check("b", now=2)  # independent key
    limiter.check("a", now=61)  # first event expired


def test_oversized_body_rejected_before_parsing(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent, max_audio_bytes=1000) as client:
        response = client.post(
            "/api/v1/voice-turn", files={"file": ("a.wav", b"\0" * 400_000, "audio/wav")}
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.headers["X-Request-ID"]


def test_unsafe_request_id_is_replaced(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent) as client:
        assert client.get("/health", headers={"X-Request-ID": "trace-1"}).headers["X-Request-ID"] == "trace-1"
        replaced = client.get("/health", headers={"X-Request-ID": "bad\nvalue<script>"}).headers["X-Request-ID"]
        assert len(replaced) == 32


def test_docs_disabled_in_production(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent, environment="production") as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
    with make_client(settings, agent) as client:
        assert client.get("/openapi.json").status_code == 200


def test_validation_errors_do_not_echo_input(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent) as client:
        response = client.post("/api/v1/chat", json={"text": "my secret PIN 1234", "speed": 9})
    assert response.status_code == 422
    assert "1234" not in response.text
    assert response.json()["error"]["code"] == "validation_error"


class FakeRequest:
    def __init__(self, disconnect_after: int) -> None:
        self.checks = 0
        self.disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self.checks += 1
        return self.checks >= self.disconnect_after


async def test_work_is_cancelled_when_client_disconnects() -> None:
    cancelled = asyncio.Event()

    async def slow() -> str:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    with pytest.raises(ClientDisconnectedError):
        await cancel_on_disconnect(FakeRequest(2), slow(), poll_seconds=0.01)  # type: ignore[arg-type]
    assert cancelled.is_set()


async def test_work_completes_while_client_connected() -> None:
    async def quick() -> str:
        return "done"

    assert await cancel_on_disconnect(FakeRequest(99), quick(), poll_seconds=0.01) == "done"  # type: ignore[arg-type]


def test_rate_limit_cannot_be_bypassed_with_made_up_auth_headers(settings: Settings, agent: VoiceAgent) -> None:
    # No API token configured: any Authorization header is accepted, so it must not
    # select a fresh rate-limit bucket.
    with make_client(settings, agent, rate_limit_per_minute=2) as client:
        body = {"text": "Hi", "synthesize": False}
        codes = [
            client.post("/api/v1/chat", json=body, headers={"Authorization": f"Bearer fake-{i}"}).status_code
            for i in range(3)
        ]
    assert codes == [200, 200, 429]


def test_production_requires_api_token() -> None:
    from pydantic import SecretStr, ValidationError

    with pytest.raises(ValidationError, match="API_AUTH_TOKEN is required"):
        Settings(_env_file=None, environment="production", api_auth_token=None)
    Settings(_env_file=None, environment="production", api_auth_token=SecretStr("t"))
    Settings(_env_file=None, environment="production", api_auth_token=None, allow_unauthenticated=True)


def test_chunked_body_over_limit_is_rejected(settings: Settings, agent: VoiceAgent) -> None:
    """No Content-Length header: the middleware must count streamed bytes."""

    def chunks():
        for _ in range(50):
            yield b"\0" * 10_000

    with make_client(settings, agent, max_audio_bytes=1000) as client:
        response = client.post(
            "/api/v1/voice-turn",
            content=chunks(),
            headers={"Content-Type": "multipart/form-data; boundary=x"},
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert not agent.stt.calls  # type: ignore[union-attr]


def test_upstream_error_text_is_bounded() -> None:
    import httpx

    from app.services.http import MAX_UPSTREAM_MESSAGE_CHARS, error_from_response

    response = httpx.Response(400, json={"error": "bad", "message": "x\n" * 5000})
    error = error_from_response(response, "Sonex")
    assert len(error.upstream_message or "") <= MAX_UPSTREAM_MESSAGE_CHARS
    assert "\n" not in error.message


def test_cors_allows_only_configured_origins(settings: Settings, agent: VoiceAgent) -> None:
    with make_client(settings, agent, cors_allow_origins=["https://my-app.streamlit.app"]) as client:
        ok = client.options(
            "/api/v1/conversations/abc",
            headers={
                "Origin": "https://my-app.streamlit.app",
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == "https://my-app.streamlit.app"
        assert "PATCH" in ok.headers["access-control-allow-methods"]
        other = client.get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in other.headers


def test_cors_origins_from_env_and_no_wildcard_in_production(monkeypatch) -> None:
    from pydantic import SecretStr, ValidationError

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://a.streamlit.app/, https://b.example.com")
    assert Settings(_env_file=None).cors_allow_origins == ["https://a.streamlit.app", "https://b.example.com"]
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "*")
    with pytest.raises(ValidationError, match="not allowed when ENVIRONMENT=production"):
        Settings(_env_file=None, environment="production", api_auth_token=SecretStr("t"))
