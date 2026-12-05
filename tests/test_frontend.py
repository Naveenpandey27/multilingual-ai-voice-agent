"""Streamlit frontend against a real (in-thread) FastAPI backend with fake providers.

Uses Streamlit's ``AppTest`` to run the script headlessly. Verifies that the UI renders
its states and only talks to the backend API.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
import uvicorn
from streamlit.testing.v1 import AppTest

from app.container import ServiceContainer
from app.core.config import Settings
from app.main import create_app
from app.pipeline.voice_agent import VoiceAgent
from tests.conftest import FakeLLM

APP = str(Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def backend_url(settings: Settings, agent: VoiceAgent, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    port = free_port()
    app = create_app(container=ServiceContainer(settings=settings, agent=agent))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("BACKEND_URL", url)
    yield url
    server.should_exit = True
    thread.join(timeout=5)


def run_app() -> AppTest:
    st.cache_data.clear()  # the app caches backend reads process-wide
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_empty_state_shows_welcome_and_composer(backend_url: str) -> None:
    at = run_app()
    assert any("Talk to your multilingual assistant" in h.proto.body for h in at.get("html"))
    assert at.chat_input
    modes = [w for w in at.get("button_group") if w.proto.id.endswith("input_mode") or "input_mode" in w.proto.id]
    assert modes, "Record/Upload switch missing"
    assert not at.error


def test_text_turn_shows_messages_audio_and_metrics(backend_url: str, fake_llm: FakeLLM) -> None:
    fake_llm.reply = "Namaste! Main aapki madad kar sakta hoon."
    at = run_app()
    at.chat_input[0].set_value("Yaar mujhe help chahiye").run()
    assert not at.exception, at.exception

    user, assistant = at.chat_message
    assert user.markdown[0].value == "Yaar mujhe help chahiye"
    assert assistant.markdown[0].value == "Namaste! Main aapki madad kar sakta hoon."
    assert any(b.label == "↻ Replay" for b in at.button)  # audio is playable and replayable
    assert any("Experiment panel" in e.label for e in at.expander)
    labels = {m.label for m in at.metric}
    assert {"Speech recognition", "LLM response", "Speech synthesis", "Total response", "Detected language"} <= labels


def test_failed_reply_offers_retry(backend_url: str, fake_llm: FakeLLM) -> None:
    fake_llm.fail = True
    at = run_app()
    at.chat_input[0].set_value("Hello").run()
    assert any(b.label == "↻ Retry reply" for b in at.button)

    fake_llm.fail = False
    next(b for b in at.button if b.label == "↻ Retry reply").click().run()
    assert not at.exception, at.exception
    assert at.chat_message[1].markdown[0].value == fake_llm.reply


def test_unreachable_backend_shows_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKEND_URL", f"http://127.0.0.1:{free_port()}")
    at = run_app()
    assert any("Can't reach the backend" in e.value for e in at.error)
