"""Shared fixtures and fakes. No test touches the network or the real ``.env``."""

from __future__ import annotations

import io
import wave
from collections.abc import Sequence

import pytest

from app.audio.validation import AudioInput
from app.conversation.manager import ConversationManager
from app.conversation.memory import ConversationMemory
from app.conversation.store import InMemoryConversationStore
from app.core.config import Settings
from app.core.errors import ProviderUnavailableError
from app.pipeline.metadata import PipelineMetadata
from app.pipeline.voice_agent import VoiceAgent
from app.services.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.services.llm.service import LLMService
from app.services.stt.base import SpeechToTextService, TranscriptionResult
from app.core.jsonl import JsonlLog
from app.language import Language
from app.services.tts.base import (
    SynthesisOptions,
    SynthesisResult,
    TextToSpeechService,
    VoiceInfo,
)
from app.speech import AudioFileStore, SpeechGenerator, VoiceCatalog, VoiceConfig, VoiceSelector
from app.speech.records import TtsGenerationRecord


def make_wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    """A silent mono 16-bit WAV clip."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


async def no_sleep(_: float) -> None:
    """Replacement for ``asyncio.sleep`` so retry tests run instantly."""


class FakeSTT(SpeechToTextService):
    name = "fake-stt"

    def __init__(self, text: str = "Hello there") -> None:
        self.text = text
        self.calls: list[AudioInput] = []

    async def transcribe(self, audio: AudioInput) -> TranscriptionResult:
        self.calls.append(audio)
        return TranscriptionResult(
            text=self.text, duration_seconds=0.5, model="fake", provider=self.name, request_id="r1"
        )


class FakeLLM(LLMProvider):
    """Returns ``reply`` (or the next item of ``replies``); can be told to fail."""

    name = "fake-llm"

    def __init__(self, reply: str = "Hi! How can I help?") -> None:
        self.reply = reply
        self.replies: list[str] = []
        self.fail = False
        self.finish_reason: str | None = "stop"
        self.calls: list[list[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        self.calls.append(list(messages))
        if self.fail:
            raise ProviderUnavailableError("LLM down", provider=self.name, upstream_status=503)
        text = self.replies.pop(0) if self.replies else self.reply
        return LLMResponse(
            text=text,
            model="fake",
            provider=self.name,
            finish_reason=self.finish_reason,
            prompt_tokens=40,
            completion_tokens=10,
            total_tokens=50,
        )

    @property
    def system_prompt(self) -> str:
        """System prompt of the latest call."""
        return self.calls[-1][0].content


FAKE_VOICES = [
    VoiceInfo(id="v_hi", name="Priya", language="Hindi", gender="female", type="platform"),
    VoiceInfo(id="v_en", name="Diya", language="English", gender="female", type="platform", tags=["Indian"]),
    VoiceInfo(id="v_hg", name="Shruti", language="Hinglish", gender="female", type="platform"),
    VoiceInfo(id="v_us", name="Mark", language="English", gender="male", type="platform", tags=["American"]),
]

TEST_VOICE_CONFIG = VoiceConfig(
    supported_languages=(Language.HINDI, Language.ENGLISH, Language.HINGLISH),
    default_voices={Language.HINDI: "v_hi", Language.ENGLISH: "v_en", Language.HINGLISH: "v_hg"},
    native_voice_languages={
        Language.HINDI: ("Hindi", "Hinglish"),
        Language.ENGLISH: ("English",),
        Language.HINGLISH: ("Hinglish", "Hindi"),
    },
    fallback_voice="v_en",
)


class FakeTTS(TextToSpeechService):
    name = "fake-tts"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, str | None]] = []
        self.options: list[SynthesisOptions | None] = []

    async def synthesize(
        self, text: str, *, voice_id: str | None = None, options: SynthesisOptions | None = None
    ) -> SynthesisResult:
        self.calls.append((text, voice_id))
        self.options.append(options)
        if self.fail:
            raise ProviderUnavailableError("TTS down", provider=self.name)
        return SynthesisResult(
            audio=b"ID3fake-mp3",
            content_type="audio/mpeg",
            output_format="mp3",
            provider=self.name,
            voice_id=voice_id,
            latency_ms=120.0,
            total_latency_ms=125.0,
            chars_billed=len(text),
        )

    async def list_voices(self) -> list[VoiceInfo]:
        return list(FAKE_VOICES)


def make_speech(tts: TextToSpeechService, tmp_path, config: VoiceConfig = TEST_VOICE_CONFIG) -> SpeechGenerator:
    return SpeechGenerator(
        tts,
        VoiceSelector(config, VoiceCatalog(tts)),
        store=AudioFileStore(tmp_path / "audio", ttl_seconds=60, max_files=10),
        log=JsonlLog(tmp_path / "tts.jsonl", TtsGenerationRecord),
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        sonex_api_key="test-key",
        llm_provider="mock",
        sonex_max_retries=2,
        sonex_backoff_base_seconds=0,
        stt_experiment_log_path=str(tmp_path / "experiments.jsonl"),
        pipeline_log_path=str(tmp_path / "pipeline.jsonl"),
        tts_log_path=str(tmp_path / "tts.jsonl"),
        sqlite_path=str(tmp_path / "conversations.db"),
        rate_limit_per_minute=0,
    )


@pytest.fixture
def wav_bytes() -> bytes:
    return make_wav()


@pytest.fixture
def fake_stt() -> FakeSTT:
    return FakeSTT()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_tts() -> FakeTTS:
    return FakeTTS()


@pytest.fixture
def speech(fake_tts: FakeTTS, tmp_path) -> SpeechGenerator:
    return make_speech(fake_tts, tmp_path)


def make_conversations(llm: LLMProvider | None, **memory_options) -> ConversationManager:
    memory = ConversationMemory(InMemoryConversationStore(), **({"max_history_turns": 5} | memory_options))
    return ConversationManager(
        memory, LLMService(llm) if llm else None, system_prompt="Be brief."
    )


@pytest.fixture
def conversations(fake_llm: FakeLLM) -> ConversationManager:
    return make_conversations(fake_llm)


@pytest.fixture
def pipeline_log(tmp_path) -> JsonlLog[PipelineMetadata]:
    return JsonlLog(tmp_path / "pipeline.jsonl", PipelineMetadata)


@pytest.fixture
def agent(
    fake_stt: FakeSTT,
    speech: SpeechGenerator,
    conversations: ConversationManager,
    pipeline_log: JsonlLog[PipelineMetadata],
) -> VoiceAgent:
    return VoiceAgent(stt=fake_stt, conversations=conversations, speech=speech, log=pipeline_log)
