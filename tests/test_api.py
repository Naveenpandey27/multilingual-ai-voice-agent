import base64
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.container import ServiceContainer
from app.core.config import Settings
from app.main import create_app
from app.pipeline.voice_agent import VoiceAgent


@pytest.fixture
def client(settings: Settings, agent: VoiceAgent) -> Iterator[TestClient]:
    app = create_app(container=ServiceContainer(settings=settings, agent=agent))
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_services(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["services"] == {"stt": "fake-stt", "tts": "fake-tts", "llm": "fake-llm", "web_search": None}
    assert response.json()["auth_required"] is False
    assert response.headers["X-Request-ID"]


def test_ready_checks_dependencies_without_calling_providers(client: TestClient, fake_stt, fake_llm, fake_tts) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"conversation_store": "ok", "audio_storage": "ok", "stt": "ok", "llm": "ok", "tts": "ok"}
    assert not fake_stt.calls and not fake_llm.calls and not fake_tts.calls


def test_ready_fails_when_the_store_is_broken(client: TestClient, agent) -> None:
    async def broken(limit: int = 1):
        raise OSError("disk gone")

    agent.conversations.memory.store.list_conversations = broken
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["conversation_store"] == "failed"


def test_voice_turn_returns_transcript_reply_audio_and_metadata(client: TestClient, wav_bytes: bytes) -> None:
    response = client.post(
        "/api/v1/voice-turn",
        files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        data={"conversation_id": "abc-123", "include_audio_base64": "true"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["conversation_id"] == "abc-123"
    assert body["status"] == "completed"
    assert body["transcript"] == "Hello there"
    assert body["reply_text"] == "Hi! How can I help?"
    assert body["language"]["utterance"] == "en"
    assert len(body["request_id"]) == 32
    audio = body["audio"]
    assert base64.b64decode(audio["base64"]) == b"ID3fake-mp3"
    assert audio["content_type"] == "audio/mpeg" and audio["voice"]["id"] == "v_en"
    meta = body["metadata"]
    assert set(meta["stages"]) == {"validation", "transcription", "llm", "tts"}
    assert meta["usage"]["llm_total_tokens"] == 50
    # The audio stays downloadable for replay until it expires.
    replay = client.get(audio["url"])
    assert replay.status_code == 200 and replay.content == b"ID3fake-mp3"


def test_voice_turn_llm_failure_returns_transcript(client: TestClient, fake_llm, wav_bytes: bytes) -> None:
    fake_llm.fail = True
    response = client.post("/api/v1/voice-turn", files={"file": ("a.wav", wav_bytes, "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["transcript"] == "Hello there"
    assert body["reply_text"] is None and body["audio"] is None
    assert body["errors"][0]["stage"] == "llm"


def test_voice_turn_without_speech_is_422(client: TestClient, fake_stt, wav_bytes: bytes) -> None:
    fake_stt.text = ""
    response = client.post("/api/v1/voice-turn", files={"file": ("a.wav", wav_bytes, "audio/wav")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "no_speech_detected"


def test_conversation_lifecycle(client: TestClient) -> None:
    created = client.post("/api/v1/conversations", json={"language": "hi"})
    assert created.status_code == 201
    cid = created.json()["conversation_id"]
    assert created.json()["preferred_language"] == "hi"

    turn = client.post("/api/v1/chat", json={"text": "Hello", "conversation_id": cid, "synthesize": False}).json()
    assert turn["language"]["reply"] == "hi" and turn["language"]["source"] == "preference"
    assert turn["audio"] is None

    detail = client.get(f"/api/v1/conversations/{cid}").json()
    assert [t["role"] for t in detail["turns"]] == ["user", "assistant"]
    assert detail["title"] == "Hello" and detail["turn_count"] == 2
    assert detail["turns"][1]["metadata"]["llm"]["usage"]["total_tokens"] == 50

    assert [c["conversation_id"] for c in client.get("/api/v1/conversations").json()] == [cid]
    patched = client.patch(f"/api/v1/conversations/{cid}", json={"language": "auto", "title": "Greeting"}).json()
    assert patched["preferred_language"] is None and patched["title"] == "Greeting"

    cleared = client.delete(f"/api/v1/conversations/{cid}/turns").json()
    assert cleared["turns_removed"] == 2
    assert client.get(f"/api/v1/conversations/{cid}").json()["turns"] == []

    assert client.delete(f"/api/v1/conversations/{cid}").status_code == 204
    missing = client.get(f"/api/v1/conversations/{cid}")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "conversation_not_found"


def test_chat_creates_conversation_when_missing(client: TestClient) -> None:
    response = client.post("/api/v1/chat", json={"text": "Hi", "synthesize": False})
    assert len(response.json()["conversation_id"]) == 32


def test_chat_rejects_unsupported_language(client: TestClient) -> None:
    response = client.post("/api/v1/chat", json={"text": "Hi", "language": "fr"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unsupported_audio_returns_error_envelope(client: TestClient) -> None:
    response = client.post(
        "/api/v1/voice-turn",
        files={"file": ("x.mp3", b"definitely not audio" * 20, "audio/mpeg")},
        headers={"X-Request-ID": "trace-42"},
    )
    assert response.status_code == 415
    assert response.json() == {
        "error": {
            "code": "unsupported_audio_format",
            "message": response.json()["error"]["message"],
            "request_id": "trace-42",
        }
    }


def test_invalid_conversation_id_rejected(client: TestClient) -> None:
    assert client.get("/api/v1/conversations/bad id!").status_code == 422


def test_synthesize_returns_raw_audio(client: TestClient) -> None:
    response = client.post("/api/v1/synthesize", json={"text": "Hello"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content == b"ID3fake-mp3"


def test_list_voices(client: TestClient) -> None:
    voices = client.get("/api/v1/voices").json()
    assert voices[0]["id"] == "v_hi"
    assert voices[0]["language"] == "Hindi"


def test_unconfigured_stt_returns_503(settings: Settings, agent: VoiceAgent, wav_bytes: bytes) -> None:
    agent.stt = None
    app = create_app(container=ServiceContainer(settings=settings, agent=agent))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcribe", files={"file": ("a.wav", wav_bytes, "audio/wav")}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_not_configured"


def test_build_container_without_key_disables_sonex_services() -> None:
    from app.container import build_container

    container = build_container(Settings(_env_file=None, llm_provider="mock"))
    assert container.agent.stt is None
    assert container.agent.tts is None
    assert container.agent.llm is not None


# --- Valmiki transcription & experiments ------------------------------------------------
def test_transcribe_returns_transcript_and_metadata(client: TestClient, wav_bytes: bytes) -> None:
    response = client.post(
        "/api/v1/transcribe", files={"file": ("clip.wav", wav_bytes, "audio/wav")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "Hello there"
    assert body["speech_detected"] is True
    assert body["language"] == {
        "code": "en",
        "confidence": body["language"]["confidence"],
        "source": "heuristic",
        "provider_language": None,
    }
    assert body["provider_request_id"] == "r1"
    assert body["audio"] == {"filename": "clip.wav", "format": "wav", "size_bytes": len(wav_bytes)}
    assert set(body["latency"]) == {"api_ms", "total_ms", "attempts", "real_time_factor"}


def test_transcribe_empty_transcript_is_not_an_error(
    client: TestClient, fake_stt, wav_bytes: bytes
) -> None:
    fake_stt.text = ""
    body = client.post(
        "/api/v1/transcribe", files={"file": ("a.wav", wav_bytes, "audio/wav")}
    ).json()
    assert body["text"] == ""
    assert body["speech_detected"] is False


def test_transcribe_rejects_oversized_upload(
    settings: Settings, agent: VoiceAgent, wav_bytes: bytes
) -> None:
    small = settings.model_copy(update={"max_audio_bytes": 1000})
    app = create_app(container=ServiceContainer(settings=small, agent=agent))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcribe", files={"file": ("a.wav", wav_bytes, "audio/wav")}
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "audio_too_large"


def test_experiment_endpoint_records_and_summarizes(
    client: TestClient, fake_stt, wav_bytes: bytes
) -> None:
    fake_stt.text = "Yaar kal meeting kitne baje hai"
    response = client.post(
        "/api/v1/experiments/valmiki",
        files={"file": ("h1.wav", wav_bytes, "audio/wav")},
        data={
            "category": "hinglish",
            "reference_text": "Yaar, kal meeting kitne baje hai?",
            "expected_language": "hinglish",
            "tags": "female, synthetic",
        },
    )
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["status"] == "ok"
    assert record["language"]["matches_expected"] is True
    assert record["accuracy"] == {"wer": 0.0, "cer": 0.0}
    assert record["tags"] == ["female", "synthetic"]

    records = client.get("/api/v1/experiments/valmiki/records?category=hinglish").json()
    assert [r["record_id"] for r in records] == [record["record_id"]]

    summary = client.get("/api/v1/experiments/valmiki/summary").json()
    assert summary["overall"]["records"] == 1
    assert summary["by_category"]["hinglish"]["mean_wer"] == 0.0

    export = client.get("/api/v1/experiments/valmiki/export")
    assert export.headers["content-type"].startswith("application/x-ndjson")
    assert export.text.count("\n") == 1


def test_experiment_endpoint_rejects_unknown_category(client: TestClient, wav_bytes: bytes) -> None:
    response = client.post(
        "/api/v1/experiments/valmiki",
        files={"file": ("a.wav", wav_bytes, "audio/wav")},
        data={"category": "klingon"},
    )
    assert response.status_code == 422
