"""MP3/compressed audio → WAV conversion and Valmiki's convert-and-retry fallback."""

from __future__ import annotations

import io
import math
import wave

import httpx
import pytest

av = pytest.importorskip("av")

from app.audio.transcode import BYTES_PER_SECOND, SAMPLE_RATE, convert_to_wav_sync  # noqa: E402
from app.audio.validation import AudioFormat, validate_audio  # noqa: E402
from app.core.errors import AudioTooLargeError, AudioValidationError  # noqa: E402
from app.services.http import RetryPolicy  # noqa: E402
from app.services.stt.valmiki import ValmikiService  # noqa: E402
from tests.conftest import no_sleep  # noqa: E402


def make_mp3(seconds: float = 1.0, rate: int = 44100) -> bytes:
    """A real MP3 (440 Hz tone, stereo) encoded with FFmpeg's LAME encoder."""
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=rate, layout="stereo")
        total = int(seconds * rate)
        t = np.arange(total) / rate
        tone = (0.3 * np.sin(2 * math.pi * 440 * t) * 32767).astype("<i2")
        samples = np.repeat(tone[None, :], 2, axis=0).copy()  # planar stereo
        frame_size = 1152
        for start in range(0, total, frame_size):
            chunk = samples[:, start : start + frame_size]
            frame = av.AudioFrame.from_ndarray(chunk, format="s16p", layout="stereo")
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buffer.getvalue()


def mp3_input(seconds: float = 1.0):
    return validate_audio(make_mp3(seconds), filename="voice note.mp3", max_bytes=10**7, max_seconds=600)


# --- Conversion ---------------------------------------------------------------------------
def test_mp3_is_converted_to_16k_mono_wav() -> None:
    audio = mp3_input(2.0)
    assert audio.format is AudioFormat.MP3
    wav = convert_to_wav_sync(audio, max_seconds=600, max_bytes=10**7)
    assert wav.format is AudioFormat.WAV and wav.filename == "voicenote.wav"  # already sanitized by validate_audio
    with wave.open(io.BytesIO(wav.data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SAMPLE_RATE)
        seconds = w.getnframes() / w.getframerate()
    assert 1.9 <= seconds <= 2.2  # MP3 adds a little encoder padding
    assert wav.duration_seconds == pytest.approx(seconds, abs=0.01)


def test_undecodable_file_is_a_validation_error() -> None:
    bogus = validate_audio(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 4000, filename="x.mp3", max_bytes=10**7, max_seconds=600)
    with pytest.raises(AudioValidationError):
        convert_to_wav_sync(bogus, max_seconds=600, max_bytes=10**7)


def test_decoding_stops_at_the_duration_limit() -> None:
    with pytest.raises(AudioTooLargeError, match="longer than"):
        convert_to_wav_sync(mp3_input(3.0), max_seconds=1, max_bytes=10**7)


def test_wav_must_fit_the_size_limit() -> None:
    with pytest.raises(AudioTooLargeError, match="MB limit"):
        convert_to_wav_sync(mp3_input(2.0), max_seconds=600, max_bytes=BYTES_PER_SECOND)  # ~1 s of WAV


# --- Valmiki fallback ---------------------------------------------------------------------
def valmiki(handler) -> ValmikiService:
    client = httpx.AsyncClient(base_url="https://api.sonexlabs.com", transport=httpx.MockTransport(handler))
    return ValmikiService(client, retry_policy=RetryPolicy(max_retries=0, backoff_base_seconds=0), sleep=no_sleep)


def ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"text": "namaste", "duration_seconds": 1.0, "model": "valmiki", "request_id": "r", "seconds_billed": 1.0})


def rejects_compressed(seen: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if b'filename="' in request.content and b'.wav"' not in request.content:
            return httpx.Response(400, json={"error": "invalid_audio", "message": "could not be processed"})
        return ok(request)

    return handler


async def test_rejected_mp3_is_converted_and_retried_once() -> None:
    seen: list[httpx.Request] = []
    result = await valmiki(rejects_compressed(seen)).transcribe(mp3_input())
    assert result.text == "namaste" and result.converted_from == "mp3"
    assert len(seen) == 2
    assert b"audio/mpeg" in seen[0].content and b"audio/wav" in seen[1].content
    assert seen[0].headers["Idempotency-Key"] != seen[1].headers["Idempotency-Key"]  # different payloads


async def test_accepted_mp3_is_sent_as_is() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok(request)

    result = await valmiki(handler).transcribe(mp3_input())
    assert result.converted_from is None and len(seen) == 1


async def test_too_large_rejection_is_not_retried() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(413, json={"error": "too_large", "message": "too long"})

    with pytest.raises(AudioTooLargeError):
        await valmiki(handler).transcribe(mp3_input())
    assert len(seen) == 1


async def test_rejected_wav_is_not_retried() -> None:
    from tests.conftest import make_wav

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(400, json={"error": "invalid_audio", "message": "bad"})

    wav = validate_audio(make_wav(1.0), filename="a.wav", max_bytes=10**7, max_seconds=600)
    with pytest.raises(AudioValidationError):
        await valmiki(handler).transcribe(wav)
    assert len(seen) == 1


async def test_conversion_can_be_disabled() -> None:
    seen: list[httpx.Request] = []
    client = httpx.AsyncClient(base_url="https://api.sonexlabs.com", transport=httpx.MockTransport(rejects_compressed(seen)))
    service = ValmikiService(client, retry_policy=RetryPolicy(max_retries=0), sleep=no_sleep, convert_rejected_audio=False)
    with pytest.raises(AudioValidationError):
        await service.transcribe(mp3_input())
    assert len(seen) == 1
