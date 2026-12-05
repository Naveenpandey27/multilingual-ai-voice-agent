"""Live integration tests against the real Sonex Labs API.

Skipped by default. They spend a small amount of credit (a few seconds of
transcription plus about 60 characters of synthesis). Run with::

    $env:RUN_SONEX_INTEGRATION = "1"           # PowerShell (bash: export RUN_SONEX_INTEGRATION=1)
    pytest -m integration -v

SONEX_API_KEY is read from the environment or .env.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import SecretStr

from app.audio.validation import validate_audio
from app.core.config import Settings
from app.core.errors import AudioValidationError, ProviderAuthError
from app.evaluation.metrics import word_error_rate
from app.services.http import RetryPolicy, build_http_client
from app.services.stt.valmiki import ValmikiService
from app.services.tts.panini import PaniniTTSService
from tests.conftest import make_wav

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_SONEX_INTEGRATION") != "1", reason="set RUN_SONEX_INTEGRATION=1 to run"
    ),
]

SENTENCE = "Please remind me to call the bank tomorrow morning."


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings()
    if settings.sonex_api_key is None:
        pytest.skip("SONEX_API_KEY is not configured")
    async with build_http_client(
        base_url=settings.sonex_base_url, api_key=settings.sonex_api_key, timeout_seconds=60
    ) as http:
        yield http


async def test_round_trip_tts_then_stt(client: httpx.AsyncClient) -> None:
    tts = PaniniTTSService(client, output_format="wav", sample_rate=16000)
    speech = await tts.synthesize(SENTENCE)
    audio = validate_audio(speech.audio, filename="it.wav", max_bytes=10**7, max_seconds=600)

    result = await ValmikiService(client, retry_policy=RetryPolicy(max_retries=2)).transcribe(audio)

    assert result.model
    assert result.request_id
    assert result.duration_seconds > 0
    assert result.latency_ms and result.latency_ms > 0
    assert word_error_rate(SENTENCE, result.text) < 0.3, result.text


async def test_silence_returns_empty_text_or_rejection(client: httpx.AsyncClient) -> None:
    audio = validate_audio(make_wav(1.0), filename="silence.wav", max_bytes=10**7, max_seconds=600)
    try:
        result = await ValmikiService(client).transcribe(audio)
    except AudioValidationError:
        return  # also acceptable: rejected audio is not billed
    assert isinstance(result.text, str)


async def test_invalid_key_is_reported_as_auth_error() -> None:
    settings = Settings()
    async with build_http_client(
        base_url=settings.sonex_base_url, api_key=SecretStr("vsk_invalid"), timeout_seconds=30
    ) as bad_client:
        audio = validate_audio(make_wav(0.5), max_bytes=10**7, max_seconds=600)
        with pytest.raises(ProviderAuthError):
            await ValmikiService(bad_client).transcribe(audio)
