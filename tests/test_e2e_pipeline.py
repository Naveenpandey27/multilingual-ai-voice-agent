"""End-to-end pipeline test with mocked external services.

Everything real except the network: FastAPI app, middleware, the composition root
(``build_container``), the Valmiki / Vyas / Pāṇini adapters with retries, the conversation
engine, speech generation and temporary audio storage. Sonex endpoints are emulated by
an ``httpx.MockTransport`` that follows the documented request/response shapes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx
import pytest
from fastapi.testclient import TestClient

from app.container import build_container
from app.core.config import Settings
from app.main import create_app
from tests.conftest import make_wav

API_KEY = "vsk_e2e_secret_key"
VOICES = [
    {"id": "lkwlapu6ab", "name": "Priya", "language": "Hindi", "gender": "female", "type": "platform", "tags": []},
    {"id": "9b8fsavyez", "name": "Diya", "language": "English", "gender": "female", "type": "platform", "tags": ["Indian"]},
    {"id": "p938jm67mr", "name": "Shruti", "language": "Hinglish", "gender": "female", "type": "platform", "tags": []},
]


@dataclass
class FakeSonex:
    """Emulates POST /v1/transcribe, POST /v1/chat/completions, POST /v1/speech, GET /v1/voices."""

    transcripts: list[str] = field(default_factory=lambda: ["Yaar, kal ki meeting kitne baje hai?"])
    replies: list[str] = field(default_factory=lambda: ["Kal ki meeting subah 10 baje hai."])
    fail: dict[str, int] = field(default_factory=dict)  # path -> status to return
    requests: list[httpx.Request] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path in self.fail:
            return httpx.Response(self.fail[path], json={"error": {"code": "unavailable", "message": "down"}})
        if path == "/v1/transcribe":
            text = self.transcripts.pop(0) if len(self.transcripts) > 1 else self.transcripts[0]
            return httpx.Response(
                200,
                json={"text": text, "duration_seconds": 2.4, "model": "valmiki-1", "request_id": "stt_1", "seconds_billed": 2.4},
                headers={"X-Request-Id": "stt_1"},
            )
        if path == "/v1/chat/completions":
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_1",
                    "model": "vyas",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 14, "total_tokens": 134},
                },
            )
        if path == "/v1/speech":
            text = json.loads(request.content)["text"]
            return httpx.Response(
                200,
                content=b"ID3" + b"\x00" * 64,
                headers={"Content-Type": "audio/mpeg", "X-Request-Id": "tts_1", "X-Chars-Billed": str(len(text))},
            )
        if path == "/v1/voices":
            return httpx.Response(200, json=VOICES)
        return httpx.Response(404, json={"error": {"code": "not_found", "message": path}})

    def calls(self, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]


@pytest.fixture
def sonex() -> FakeSonex:
    return FakeSonex()


@pytest.fixture
def client(sonex: FakeSonex, tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,
        environment="test",
        sonex_api_key=API_KEY,
        llm_provider="sonex",
        sonex_max_retries=1,
        sonex_backoff_base_seconds=0,
        tts_audio_dir=str(tmp_path / "audio"),
        tts_log_path=str(tmp_path / "tts.jsonl"),
        pipeline_log_path=str(tmp_path / "pipeline.jsonl"),
        stt_experiment_log_path=str(tmp_path / "exp.jsonl"),
        rate_limit_per_minute=0,
    )
    container = build_container(settings, transport=httpx.MockTransport(sonex))
    with TestClient(create_app(container=container)) as test_client:
        yield test_client


def voice_turn(client: TestClient, **form: str) -> httpx.Response:
    return client.post(
        "/api/v1/voice-turn",
        files={"file": ("speech.wav", make_wav(1.0), "audio/wav")},
        data={"include_audio_base64": "false", **form},
    )


def test_complete_voice_conversation(
    client: TestClient, sonex: FakeSonex, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    sonex.transcripts = ["Yaar, kal ki meeting kitne baje hai?", "Aur uske baad kya hai?"]
    sonex.replies = ["Kal ki meeting subah 10 baje hai.", "Uske baad 12 baje lunch hai."]

    first = voice_turn(client)
    assert first.status_code == 200, first.text
    body = first.json()
    cid = body["conversation_id"]

    # 1-4: validated audio was sent to Valmiki as multipart "file".
    [stt] = sonex.calls("/v1/transcribe")
    assert b'name="file"' in stt.content
    # 5-7: transcript and language reached the LLM with the system prompt.
    llm_body = json.loads(sonex.calls("/v1/chat/completions")[0].content)
    assert llm_body["model"] == "vyas"
    assert llm_body["messages"][-1] == {"role": "user", "content": "Yaar, kal ki meeting kitne baje hai?"}
    assert "Hinglish" in llm_body["messages"][0]["content"]
    # 8-9: the reply was spoken by the configured Hinglish voice.
    tts_body = json.loads(sonex.calls("/v1/speech")[0].content)
    assert tts_body["text"] == "Kal ki meeting subah 10 baje hai."
    assert tts_body["voice_id"] == "p938jm67mr"
    # 10: text and audio returned with per-stage metadata.
    assert body["status"] == "completed"
    assert body["transcript"] == "Yaar, kal ki meeting kitne baje hai?"
    assert body["reply_text"] == "Kal ki meeting subah 10 baje hai."
    meta = body["metadata"]
    assert {k: v["status"] for k, v in meta["stages"].items()} == {
        "validation": "ok", "transcription": "ok", "llm": "ok", "tts": "ok"
    }
    assert meta["language"]["utterance"] == "hinglish"
    assert meta["input_audio_seconds"] == 2.4
    assert meta["usage"] == {
        "stt_seconds_billed": 2.4, "llm_prompt_tokens": 120, "llm_completion_tokens": 14,
        "llm_total_tokens": 134, "tts_chars_billed": len(body["reply_text"]),
        "llm_escalation_tokens": None,
    }
    assert meta["providers"]["stt_request_id"] == "stt_1"
    assert meta["providers"]["llm_model"] == "vyas"
    audio = client.get(body["audio"]["url"])
    assert audio.status_code == 200 and audio.content.startswith(b"ID3")

    # Follow-up in the same conversation carries the history.
    second = voice_turn(client, conversation_id=cid).json()
    assert second["request_id"] != body["request_id"]
    messages = json.loads(sonex.calls("/v1/chat/completions")[1].content)["messages"]
    assert [m["content"] for m in messages[1:]] == [
        "Yaar, kal ki meeting kitne baje hai?",
        "Kal ki meeting subah 10 baje hai.",
        "Aur uske baad kya hai?",
    ]

    history = client.get(f"/api/v1/conversations/{cid}").json()
    assert history["turn_count"] == 4
    assert history["turns"][1]["metadata"]["audio"]["audio_id"] == body["audio"]["audio_id"]

    # The key is only ever sent to Sonex, never returned or logged.
    assert all(r.headers["authorization"] == f"Bearer {API_KEY}" for r in sonex.requests)
    assert API_KEY not in first.text and API_KEY not in caplog.text


def test_llm_outage_returns_transcript_after_retrying(client: TestClient, sonex: FakeSonex) -> None:
    sonex.fail["/v1/chat/completions"] = 503
    body = voice_turn(client).json()
    assert body["status"] == "failed"
    assert body["transcript"] == "Yaar, kal ki meeting kitne baje hai?"
    assert body["errors"][0] | {"message": None} == {
        "stage": "llm", "code": "provider_unavailable", "message": None,
        "provider": "Sonex Vyas", "upstream_status": 503, "retryable": True,
    }
    assert len(sonex.calls("/v1/chat/completions")) == 2  # 1 try + 1 retry
    assert sonex.calls("/v1/speech") == []

    # Retrying via /chat with the transcript does not call Valmiki again.
    del sonex.fail["/v1/chat/completions"]
    retry = client.post(
        "/api/v1/chat", json={"text": body["transcript"], "conversation_id": body["conversation_id"]}
    ).json()
    assert retry["status"] == "completed"
    assert len(sonex.calls("/v1/transcribe")) == 1


def test_tts_outage_returns_reply_text(client: TestClient, sonex: FakeSonex) -> None:
    sonex.fail["/v1/speech"] = 503
    body = voice_turn(client).json()
    assert body["status"] == "partial"
    assert body["reply_text"] == "Kal ki meeting subah 10 baje hai."
    assert body["audio"] is None
    assert body["errors"][0]["stage"] == "tts"


def test_stt_outage_is_an_error_response(client: TestClient, sonex: FakeSonex) -> None:
    sonex.fail["/v1/transcribe"] = 503
    response = voice_turn(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_unavailable"
    assert sonex.calls("/v1/chat/completions") == []


def test_sessions_are_isolated(client: TestClient, sonex: FakeSonex) -> None:
    a = voice_turn(client, conversation_id="session-a").json()
    b = voice_turn(client, conversation_id="session-b").json()
    assert a["conversation_id"] == "session-a" and b["conversation_id"] == "session-b"
    second_prompt = json.loads(sonex.calls("/v1/chat/completions")[1].content)["messages"]
    assert len(second_prompt) == 2  # system + user: nothing from session-a leaked in
