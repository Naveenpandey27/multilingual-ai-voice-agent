"""ValmikiService against mocked responses shaped like the Sonex OpenAPI spec."""

from __future__ import annotations

import logging
from collections.abc import Callable

import httpx
import pytest

from app.audio.validation import AudioInput, validate_audio
from app.core.errors import (
    AudioTooLargeError,
    AudioValidationError,
    ProviderAuthError,
    ProviderError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    UnsupportedAudioFormatError,
)
from app.services.http import RetryPolicy
from app.services.stt.valmiki import ValmikiService
from tests.conftest import make_wav, no_sleep

API_KEY = "vsk_unit_test_secret"
POLICY = RetryPolicy(max_retries=2, backoff_base_seconds=0)

Handler = Callable[[httpx.Request], httpx.Response]


def ok_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "text": "Hello, how are you?",
        "duration_seconds": 1.0,
        "model": "valmiki",
        "request_id": "req_abc",
        "seconds_billed": 1.0,
    }
    body.update(overrides)
    return body


def service(handler: Handler) -> ValmikiService:
    client = httpx.AsyncClient(
        base_url="https://api.sonexlabs.com",
        headers={"Authorization": f"Bearer {API_KEY}"},
        transport=httpx.MockTransport(handler),
    )
    return ValmikiService(client, retry_policy=POLICY, sleep=no_sleep)


@pytest.fixture
def audio() -> AudioInput:
    return validate_audio(make_wav(1.0), filename="private-name.wav", max_bytes=10**7, max_seconds=600)


def error(status: int, error_code: str, message: str, **headers: str) -> httpx.Response:
    return httpx.Response(status, json={"error": error_code, "message": message}, headers=headers)


# --- Request contract ---------------------------------------------------------------------
async def test_request_matches_documented_contract(audio: AudioInput) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    await service(handler).transcribe(audio)

    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.sonexlabs.com/v1/transcribe"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.headers["Content-Type"].startswith("multipart/form-data")
    assert b'name="file"; filename="private-name.wav"' in request.content
    assert b"Content-Type: audio/wav" in request.content
    assert audio.data in request.content
    assert len(request.headers["Idempotency-Key"]) == 32
    assert "api_key" not in str(request.url)  # key never travels in the URL


# --- Response handling --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("What is the weather in Mumbai today?", "english"),
        ("आज मुंबई में मौसम कैसा है?", "hindi"),
        ("Yaar aaj Mumbai ka weather kaisa hai?", "hinglish"),
        ("मुझे next week की flight book करनी है", "code_switching"),
        ("", "no_speech"),
    ],
)
async def test_returns_transcript_and_metadata(audio: AudioInput, text: str, label: str) -> None:
    result = await service(lambda r: httpx.Response(200, json=ok_body(text=text))).transcribe(audio)

    assert result.text == text
    assert result.speech_detected is bool(text)
    assert result.model == "valmiki"
    assert result.provider == "sonex-valmiki"
    assert result.request_id == "req_abc"
    assert result.seconds_billed == 1.0
    assert result.duration_seconds == 1.0
    assert result.provider_language is None  # Valmiki documents no language field
    assert result.attempts == 1
    assert result.latency_ms is not None and result.latency_ms >= 0
    assert result.total_latency_ms is not None and result.total_latency_ms >= result.latency_ms
    assert result.real_time_factor is not None


async def test_optional_seconds_billed_may_be_absent(audio: AudioInput) -> None:
    body = ok_body()
    del body["seconds_billed"]
    result = await service(lambda r: httpx.Response(200, json=body)).transcribe(audio)
    assert result.seconds_billed is None


async def test_undocumented_fields_are_preserved_not_interpreted(audio: AudioInput) -> None:
    body = ok_body(language="hi", segments=[{"start": 0}])
    result = await service(lambda r: httpx.Response(200, json=body)).transcribe(audio)
    assert result.provider_metadata == {"language": "hi", "segments": [{"start": 0}]}
    assert result.provider_language is None  # we never guess what an undocumented field means


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=ok_body(duration_seconds="long")),
    ],
)
async def test_malformed_response_raises_provider_error(
    audio: AudioInput, response: httpx.Response
) -> None:
    with pytest.raises(ProviderError, match="documented schema"):
        await service(lambda r: response).transcribe(audio)


# --- Error handling -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("status", "expected", "http_status"),
    [
        (400, AudioValidationError, 400),
        (413, AudioTooLargeError, 413),
        (415, UnsupportedAudioFormatError, 415),
    ],
)
async def test_audio_rejections_become_client_errors(
    audio: AudioInput, status: int, expected: type, http_status: int
) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return error(status, "invalid_audio", "Audio could not be decoded.")

    with pytest.raises(expected) as exc_info:
        await service(handler).transcribe(audio)
    assert exc_info.value.status_code == http_status
    assert "Audio could not be decoded." in exc_info.value.message
    assert len(calls) == 1  # not retried


async def test_authentication_failure_is_not_retried(audio: AudioInput) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return error(401, "unauthorized", "Invalid API key.")

    with pytest.raises(ProviderAuthError) as exc_info:
        await service(handler).transcribe(audio)
    assert len(calls) == 1
    assert API_KEY not in exc_info.value.message


async def test_insufficient_balance(audio: AudioInput) -> None:
    with pytest.raises(ProviderQuotaError):
        await service(lambda r: httpx.Response(402)).transcribe(audio)


async def test_rate_limit_retries_with_same_idempotency_key(audio: AudioInput) -> None:
    keys: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1"},
                json={
                    "error": "rate_limit_exceeded",
                    "message": "Rate limit exceeded (5 requests/sec). Retry after 1 second(s).",
                    "limit_type": "burst",
                    "limit": 5,
                    "retry_after_seconds": 1,
                },
            )
        return httpx.Response(200, json=ok_body())

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    svc = service(handler)
    svc._sleep = record_sleep
    result = await svc.transcribe(audio)

    assert result.attempts == 2
    assert keys[0] == keys[1]  # replay is free per the docs
    assert sleeps == [1.0]  # honoured Retry-After


async def test_rate_limit_exhausted(audio: AudioInput) -> None:
    with pytest.raises(ProviderRateLimitError) as exc_info:
        await service(
            lambda r: error(429, "rate_limit_exceeded", "slow down", **{"Retry-After": "1"})
        ).transcribe(audio)
    assert exc_info.value.retry_after == 1.0


async def test_service_busy_then_recovers(audio: AudioInput) -> None:
    responses = iter([error(503, "busy", "Transcription busy"), httpx.Response(200, json=ok_body())])
    result = await service(lambda r: next(responses)).transcribe(audio)
    assert result.attempts == 2


async def test_timeouts_exhaust_retries(audio: AudioInput) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await service(handler).transcribe(audio)
    assert len(calls) == 3


async def test_network_error_then_success(audio: AudioInput) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json=ok_body())

    result = await service(handler).transcribe(audio)
    assert result.attempts == 2


# --- Privacy ------------------------------------------------------------------------------
async def test_logs_contain_no_secret_audio_filename_or_transcript(
    audio: AudioInput, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    secret_text = "my account number is 12345"
    responses = iter([error(503, "busy", "busy"), httpx.Response(200, json=ok_body(text=secret_text))])
    await service(lambda r: next(responses)).transcribe(audio)

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "Valmiki transcribed" in logged
    assert API_KEY not in logged
    assert "private-name" not in logged
    assert secret_text not in logged
    assert "RIFF" not in logged
