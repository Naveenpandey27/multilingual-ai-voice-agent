"""Live integration tests for Sonex Pāṇini.

Skipped by default. They are kept deliberately small to save credits: about 170 TTS
characters and about 15 seconds of Valmiki transcription (used to check that the
speech is intelligible). Run with::

    $env:RUN_SONEX_INTEGRATION = "1"           # bash: export RUN_SONEX_INTEGRATION=1
    pytest tests/integration/test_panini_live.py -m integration -v -s
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator

import httpx
import pytest

from app.audio.validation import validate_audio
from app.core.config import Settings
from app.core.errors import UnknownVoiceError
from app.evaluation.metrics import character_error_rate
from app.services.http import build_http_client
from app.services.stt.valmiki import ValmikiService
from app.services.tts.base import SynthesisOptions
from app.services.tts.panini import PaniniTTSService
from app.speech import SpeechGenerator, VoiceCatalog, VoiceConfig, VoiceSelector

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_SONEX_INTEGRATION") != "1", reason="set RUN_SONEX_INTEGRATION=1 to run"
    ),
]

WAV_16K = SynthesisOptions(output_format="wav", sample_rate=16000)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings()
    if settings.sonex_api_key is None:
        pytest.skip("SONEX_API_KEY is not configured")
    async with build_http_client(
        base_url=settings.sonex_base_url, api_key=settings.sonex_api_key, timeout_seconds=60
    ) as http:
        yield http


@pytest.fixture
def speech(client: httpx.AsyncClient) -> SpeechGenerator:
    tts = PaniniTTSService(client)
    config = VoiceConfig.load(Settings().tts_voice_config_path)
    return SpeechGenerator(tts, VoiceSelector(config, VoiceCatalog(tts)))


async def test_configured_default_voices_exist(speech: SpeechGenerator) -> None:
    """Free: GET /v1/voices. Catches retired voice IDs in config/voices.json."""
    ids = {v.id for v in await speech.voices.catalog.voices()}
    missing = set(speech.voices.config.default_voices.values()) - ids
    assert not missing, f"config/voices.json references unknown voices: {missing}"


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("hindi", "नमस्ते, आज मौसम बहुत अच्छा है।"),
        ("english", "Your appointment is confirmed for tomorrow."),
        ("hinglish", "Yaar, kal meeting kitne baje hai?"),
        ("numbers", "Your total is 250 rupees, due on 5 March."),
    ],
)
async def test_round_trip_is_intelligible(
    speech: SpeechGenerator, client: httpx.AsyncClient, label: str, text: str
) -> None:
    generated = await speech.generate(text, options=WAV_16K, persist=False)
    result = generated.result
    assert result.audio[:4] == b"RIFF"
    assert result.chars_billed == len(text)
    assert not result.voice_fallback

    audio = validate_audio(result.audio, filename=f"{label}.wav", max_bytes=10**7, max_seconds=600)
    transcript = await ValmikiService(client).transcribe(audio)
    cer = character_error_rate(text, transcript.text)
    print(
        f"\n[{label}] voice={generated.voice.voice.name if generated.voice.voice else generated.voice.voice_id} "
        f"tts={result.latency_ms:.0f}ms dur={result.duration_seconds}s\n"
        f"   in : {text}\n   out: {transcript.text}\n   CER={cer:.2f}",
        file=sys.stderr,
    )
    # Hinglish comes back from Valmiki in Devanagari, so CER against Roman text is not
    # meaningful there; only require that something intelligible was heard.
    assert transcript.text.strip()
    if label != "hinglish":
        assert cer < 0.35


async def test_stream_endpoint_first_audio(client: httpx.AsyncClient) -> None:
    tts = PaniniTTSService(client)
    async with await tts.open_stream("Hello! This is a streaming test.") as stream:
        first = await anext(stream.chunks)
        rest = [c async for c in stream.chunks]
    assert first[:4] == b"RIFF"
    assert len(first) + sum(map(len, rest)) > 1000
    print(f"\n[stream] headers after {stream.headers_latency_ms:.0f} ms", file=sys.stderr)


async def test_unknown_voice_is_rejected_before_billing(speech: SpeechGenerator) -> None:
    with pytest.raises(UnknownVoiceError):
        await speech.generate("Hello", voice_id="definitely-not-a-voice")
