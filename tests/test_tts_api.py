"""TTS HTTP endpoints."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Iterator

import pytest
from fastapi.testclient import TestClient

from app.container import ServiceContainer
from app.core.config import Settings
from app.core.errors import ProviderUnavailableError
from app.main import create_app
from app.pipeline.voice_agent import VoiceAgent
from app.services.tts.base import SpeechStream
from tests.conftest import FakeTTS, make_speech


@pytest.fixture
def client(settings: Settings, agent: VoiceAgent) -> Iterator[TestClient]:
    app = create_app(container=ServiceContainer(settings=settings, agent=agent))
    with TestClient(app) as test_client:
        yield test_client


def test_tts_returns_metadata_and_downloadable_audio(client: TestClient) -> None:
    response = client.post("/api/v1/tts", json={"text": "नमस्ते, आप कैसे हैं?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["language"] == {"code": "hi", "source": "detected"}
    assert body["voice"]["id"] == "v_hi"
    assert body["voice"]["name"] == "Priya"
    assert body["voice"]["source"] == "language_default"
    assert body["format"] == "mp3"
    assert body["latency"]["api_ms"] == 120.0
    assert body["audio_base64"] is None
    assert body["record_id"]

    audio = client.get(body["audio_url"])
    assert audio.status_code == 200
    assert audio.content == b"ID3fake-mp3"
    assert audio.headers["content-type"] == "audio/mpeg"
    assert audio.headers["cache-control"] == "private, no-store"


def test_tts_can_embed_base64(client: TestClient) -> None:
    body = client.post(
        "/api/v1/tts", json={"text": "Hello there", "include_audio_base64": True}
    ).json()
    assert base64.b64decode(body["audio_base64"]) == b"ID3fake-mp3"
    assert body["voice"]["id"] == "v_en"


def test_tts_hinglish_and_explicit_voice(client: TestClient) -> None:
    body = client.post(
        "/api/v1/tts", json={"text": "Yaar kal meeting kitne baje hai?", "voice_id": "v_us"}
    ).json()
    assert body["language"]["code"] == "hinglish"
    assert body["voice"]["id"] == "v_us"
    assert "accent" in body["voice"]["accent_note"]


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"text": "   "}, 422, "empty_text"),
        ({"text": "今天天气怎么样"}, 422, "unsupported_language"),
        ({"text": "Hello", "language": "fr"}, 422, "unsupported_language"),
        ({"text": "Hello", "voice_id": "nope"}, 422, "unknown_voice"),
    ],
)
def test_tts_error_envelope(client: TestClient, payload: dict, status: int, code: str) -> None:
    response = client.post("/api/v1/tts", json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "a" * 20001},
        {"text": "Hi", "speed": 3},
        {"text": "Hi", "output_format": "flac"},
        {"text": "Hi", "sample_rate": 12345},
    ],
)
def test_tts_schema_validation(client: TestClient, payload: dict) -> None:
    assert client.post("/api/v1/tts", json=payload).status_code == 422


def test_tts_provider_timeout_returns_503(settings: Settings, agent: VoiceAgent, tmp_path) -> None:
    agent.speech = make_speech(FakeTTS(fail=True), tmp_path)
    with TestClient(create_app(container=ServiceContainer(settings=settings, agent=agent))) as client:
        response = client.post("/api/v1/tts", json={"text": "Hello"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_unavailable"


def test_unknown_or_malformed_audio_id_is_404(client: TestClient) -> None:
    assert client.get("/api/v1/tts/audio/" + "0" * 32).status_code == 404
    assert client.get("/api/v1/tts/audio/not-an-id").status_code == 404


def test_temp_audio_is_deleted_on_shutdown(settings: Settings, agent: VoiceAgent) -> None:
    app = create_app(container=ServiceContainer(settings=settings, agent=agent))
    with TestClient(app) as client:
        client.post("/api/v1/tts", json={"text": "Hello"})
        assert len(list(agent.speech.store.directory.iterdir())) == 1
    assert list(agent.speech.store.directory.iterdir()) == []


def test_voices_endpoint_marks_native_languages(client: TestClient) -> None:
    voices = {v["id"]: v for v in client.get("/api/v1/tts/voices").json()}
    assert voices["v_hi"]["native_for"] == ["hi", "hinglish"]
    assert voices["v_hi"]["default_for"] == ["hi"]
    assert voices["v_us"]["native_for"] == ["en"]

    hinglish = client.get("/api/v1/tts/voices?language=hinglish").json()
    assert {v["id"] for v in hinglish} == {"v_hi", "v_hg"}
    assert client.get("/api/v1/tts/voices?language=ta").status_code == 422


def test_config_endpoint(client: TestClient) -> None:
    body = client.get("/api/v1/tts/config").json()
    assert [l["code"] for l in body["supported_languages"]] == ["hi", "en", "hinglish"]
    assert body["default_voices"]["hinglish"] == "v_hg"


def test_generations_endpoint_lists_metadata(client: TestClient) -> None:
    client.post("/api/v1/tts", json={"text": "Hello"})
    client.post("/api/v1/tts", json={"text": "नमस्ते"})
    records = client.get("/api/v1/tts/generations?language=hi").json()
    assert len(records) == 1
    assert records[0]["voice"]["id"] == "v_hi"


def test_stream_endpoint_relays_audio(settings: Settings, agent: VoiceAgent, tmp_path) -> None:
    class StreamingTTS(FakeTTS):
        async def open_stream(self, text, *, voice_id=None, options=None):
            async def chunks() -> AsyncIterator[bytes]:
                yield b"RIFFhead"
                yield b"pcm-data"

            return SpeechStream(chunks(), "audio/wav", 24000, self.name, request_id="s1", voice_id=voice_id)

    agent.speech = make_speech(StreamingTTS(), tmp_path)
    with TestClient(create_app(container=ServiceContainer(settings=settings, agent=agent))) as client:
        response = client.post("/api/v1/tts/stream", json={"text": "नमस्ते"})
    assert response.status_code == 200
    assert response.content == b"RIFFheadpcm-data"
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-voice-id"] == "v_hi"
    assert response.headers["x-language"] == "hi"


def test_legacy_synthesize_returns_raw_audio_with_headers(client: TestClient) -> None:
    response = client.post("/api/v1/synthesize", json={"text": "Hello"})
    assert response.content == b"ID3fake-mp3"
    assert response.headers["x-voice-id"] == "v_en"
    assert response.headers["x-language"] == "en"
