"""PaniniTTSService against mocked responses shaped like the Sonex OpenAPI spec."""

from __future__ import annotations

import json
import logging
import struct
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from app.audio.wav import finalize_streamed_wav, pcm_wav_duration_seconds
from app.core.errors import (
    EmptyTextError,
    ProviderAuthError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    SynthesisRejectedError,
    TextTooLongError,
)
from app.services.http import RetryPolicy
from app.services.tts.base import SynthesisOptions
from app.services.tts.panini import PaniniTTSService
from tests.conftest import no_sleep

API_KEY = "vsk_unit_test_secret"
POLICY = RetryPolicy(max_retries=2, backoff_base_seconds=0)
Handler = Callable[[httpx.Request], httpx.Response]


def service(handler: Handler, **kwargs: object) -> PaniniTTSService:
    client = httpx.AsyncClient(
        base_url="https://api.sonexlabs.com",
        headers={"Authorization": f"Bearer {API_KEY}"},
        transport=httpx.MockTransport(handler),
    )
    return PaniniTTSService(client, retry_policy=POLICY, sleep=no_sleep, **kwargs)  # type: ignore[arg-type]


def audio_response(content: bytes = b"ID3audio", **headers: str) -> httpx.Response:
    base = {"Content-Type": "audio/mpeg", "X-Request-Id": "tts_1", "X-Chars-Billed": "5"}
    return httpx.Response(200, content=content, headers={**base, **headers})


def streamed_wav(pcm: bytes, rate: int = 16000) -> bytes:
    """WAV header with placeholder sizes (as written by a streaming server) + PCM."""
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    return (
        b"RIFF" + b"\xff\xff\xff\xff" + b"WAVE"
        + b"fmt " + struct.pack("<I", 16) + fmt
        + b"data" + b"\xff\xff\xff\xff" + pcm
    )


# --- Request contract per language --------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते, आज मौसम कैसा है?",  # Hindi
        "Hello, how is the weather today?",  # English
        "Yaar, aaj ka weather kaisa hai?",  # Hinglish (Roman script)
        "मुझे next week की flight book करनी है।",  # code-mixed
    ],
)
async def test_sends_documented_body_for_each_language(text: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return audio_response()

    result = await service(handler).synthesize(text, voice_id="lkwlapu6ab")

    request = seen[0]
    assert str(request.url) == "https://api.sonexlabs.com/v1/speech"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "text": text,  # passed through unchanged, including Devanagari and punctuation
        "language": "auto",  # documented default; Panini detects language from text
        "speed": 1.0,
        "output_format": "mp3",
        "sample_rate": 24000,
        "voice_id": "lkwlapu6ab",
    }
    assert result.audio == b"ID3audio"
    assert result.content_type == "audio/mpeg"
    assert result.endpoint == "/v1/speech"
    assert result.request_id == "tts_1"
    assert result.chars_billed == 5
    assert result.latency_ms is not None and result.attempts == 1


async def test_numbers_and_punctuation_are_not_rewritten() -> None:
    text = "Your order #4521 costs ₹1,299.50 — delivery on 12/05 at 10:30 AM!"
    bodies: list[dict] = []
    await service(lambda r: bodies.append(json.loads(r.content)) or audio_response()).synthesize(text)
    assert bodies[0]["text"] == text


async def test_options_override_defaults_and_voice_is_optional() -> None:
    bodies: list[dict] = []
    tts = service(lambda r: bodies.append(json.loads(r.content)) or audio_response(), default_voice_id=None)
    await tts.synthesize("Hi", options=SynthesisOptions(output_format="opus", sample_rate=48000, speed=1.25))
    assert bodies[0]["output_format"] == "opus"
    assert bodies[0]["sample_rate"] == 48000
    assert bodies[0]["speed"] == 1.25
    assert "voice_id" not in bodies[0]  # Panini platform default


@pytest.mark.parametrize(
    "options",
    [
        SynthesisOptions(output_format="flac"),
        SynthesisOptions(sample_rate=12345),
        SynthesisOptions(speed=3.0),
    ],
)
async def test_rejects_options_outside_documented_ranges(options: SynthesisOptions) -> None:
    with pytest.raises(ValueError):
        await service(lambda r: audio_response()).synthesize("Hi", options=options)


async def test_wav_output_reports_duration() -> None:
    wav = finalize_streamed_wav(streamed_wav(b"\x00\x00" * 16000))  # 1 s at 16 kHz
    tts = service(lambda r: audio_response(wav, **{"Content-Type": "audio/wav"}), output_format="wav")
    result = await tts.synthesize("Hello")
    assert result.duration_seconds == pytest.approx(1.0)


async def test_voice_fallback_is_reported() -> None:
    tts = service(
        lambda r: audio_response(
            **{"X-Voice-Fallback": "true", "X-Voice-Fallback-Reason": "unknown voice"}
        )
    )
    result = await tts.synthesize("Hello", voice_id="nope")
    assert result.voice_fallback is True
    assert result.voice_fallback_reason == "unknown voice"


# --- Input limits -------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["", "   \n "])
async def test_empty_input_never_calls_api(text: str) -> None:
    calls: list[int] = []
    with pytest.raises(EmptyTextError):
        await service(lambda r: calls.append(1) or audio_response()).synthesize(text)
    assert calls == []


async def test_text_over_20000_chars_rejected_locally() -> None:
    calls: list[int] = []
    with pytest.raises(TextTooLongError):
        await service(lambda r: calls.append(1) or audio_response()).synthesize("a" * 20001)
    assert calls == []


async def test_long_text_uses_stream_endpoint_and_returns_valid_wav() -> None:
    seen: list[httpx.Request] = []
    pcm = b"\x01\x00" * 32000  # 2 s at 16 kHz

    async def chunks() -> AsyncIterator[bytes]:
        data = streamed_wav(pcm)
        yield data[:100]  # header + first PCM bytes, then the rest
        yield data[100:]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=chunks(), headers={"Content-Type": "audio/wav", "X-Chars-Billed": "6000"})

    text = "This is a long sentence. " * 240  # 6,000 characters
    result = await service(handler).synthesize(text, options=SynthesisOptions(sample_rate=16000))

    assert seen[0].url.path == "/v1/speech/stream"
    assert seen[0].headers["Idempotency-Key"]
    assert result.endpoint == "/v1/speech/stream"
    assert result.output_format == "wav"  # stream endpoint is always WAV
    assert result.content_type == "audio/wav"
    assert result.chars_billed == 6000
    assert result.duration_seconds == pytest.approx(2.0)
    # Header sizes were fixed up so players accept the file.
    riff_size, = struct.unpack_from("<I", result.audio, 4)
    assert riff_size == len(result.audio) - 8


async def test_interrupted_stream_is_retried_with_same_idempotency_key() -> None:
    keys: list[str] = []

    async def broken() -> AsyncIterator[bytes]:
        yield streamed_wav(b"")[:44]
        raise httpx.ReadError("connection reset")

    async def complete() -> AsyncIterator[bytes]:
        yield streamed_wav(b"\x00\x00" * 1600)

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        return httpx.Response(200, content=broken() if len(keys) == 1 else complete())

    result = await service(handler).synthesize("x" * 5001)
    assert len(keys) == 2 and keys[0] == keys[1]  # documented: replay is not re-billed
    assert result.attempts == 2


async def test_open_stream_yields_chunks_and_metadata() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"RIFF-header"
        yield b"pcm"

    tts = service(lambda r: httpx.Response(200, content=chunks(), headers={"X-Request-Id": "s1"}))
    async with await tts.open_stream("Hello") as stream:
        data = [c async for c in stream.chunks]
    assert b"".join(data) == b"RIFF-headerpcm"
    assert stream.request_id == "s1"
    assert stream.content_type == "audio/wav"
    assert stream.headers_latency_ms is not None


# --- API errors ---------------------------------------------------------------------------
async def test_422_becomes_synthesis_rejected() -> None:
    with pytest.raises(SynthesisRejectedError) as exc_info:
        await service(
            lambda r: httpx.Response(422, json={"error": "invalid_request", "message": "text too long"})
        ).synthesize("Hi")
    assert exc_info.value.status_code == 422
    assert "text too long" in exc_info.value.message


async def test_auth_failure_not_retried_and_key_not_leaked() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": "unauthorized", "message": "Invalid API key"})

    with pytest.raises(ProviderAuthError) as exc_info:
        await service(handler).synthesize("Hi")
    assert calls == [1]
    assert API_KEY not in exc_info.value.message


async def test_insufficient_balance() -> None:
    with pytest.raises(ProviderQuotaError):
        await service(lambda r: httpx.Response(402)).synthesize("Hi")


async def test_rate_limit_retried_then_succeeds() -> None:
    responses = iter(
        [httpx.Response(429, headers={"Retry-After": "1"}, json={"error": "rate_limit_exceeded"}), audio_response()]
    )
    result = await service(lambda r: next(responses)).synthesize("Hi")
    assert result.attempts == 2


async def test_rate_limit_exhausted() -> None:
    with pytest.raises(ProviderRateLimitError):
        await service(lambda r: httpx.Response(429, json={"error": "rate_limit_exceeded"})).synthesize("Hi")


async def test_timeout_exhausts_retries() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await service(handler).synthesize("Hi")
    assert len(calls) == 3


async def test_stream_timeout_before_first_byte_is_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200, content=b"RIFFdata")

    stream = await service(handler).open_stream("Hello")
    await stream.aclose()
    assert len(calls) == 2


# --- Voices -------------------------------------------------------------------------------
async def test_list_voices_parses_catalogue() -> None:
    voices = [
        {"id": "p938jm67mr", "name": "Shruti", "language": "Hinglish", "languages": ["Hinglish"],
         "gender": "female", "provider": "panini", "type": "platform",
         "preview_url": "https://api.sonexlabs.com/v1/voices/p938jm67mr/preview",
         "tags": ["Indian", "Calling, Professional"], "created_at": None},
    ]
    result = await service(lambda r: httpx.Response(200, json=voices)).list_voices()
    assert result[0].id == "p938jm67mr"
    assert result[0].language == "Hinglish"


# --- Privacy ------------------------------------------------------------------------------
async def test_logs_have_timings_but_no_text_or_key(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    secret = "my PIN is 4321"
    await service(lambda r: audio_response()).synthesize(secret)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "Panini synthesized" in logged and " ms " in logged
    assert secret not in logged
    assert API_KEY not in logged


def test_wav_helpers_handle_non_wav() -> None:
    assert finalize_streamed_wav(b"ID3notwav") == b"ID3notwav"
    assert pcm_wav_duration_seconds(b"ID3notwav") is None
