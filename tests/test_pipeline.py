"""VoiceAgent pipeline: stage sequencing, failure handling and metadata."""

from __future__ import annotations

import pytest

from app.audio.validation import validate_audio
from app.core.errors import ConfigurationError, NoSpeechDetectedError, ProviderUnavailableError
from app.core.jsonl import JsonlLog
from app.pipeline.metadata import PipelineMetadata
from app.pipeline.voice_agent import VoiceAgent
from app.services.stt.base import SpeechToTextService
from tests.conftest import FakeLLM, FakeSTT, FakeTTS, make_conversations, make_speech


def audio(wav: bytes):
    return validate_audio(wav, max_bytes=10**7, max_seconds=600)


async def test_voice_turn_runs_every_stage_and_reports_metadata(
    agent: VoiceAgent, fake_stt: FakeSTT, fake_llm: FakeLLM, fake_tts: FakeTTS, wav_bytes: bytes
) -> None:
    fake_stt.text = "  Yaar mujhe kal ki meeting ke baare mein batao  "
    fake_llm.reply = "**Sure!** Kal subah 10 baje meeting hai."

    result = await agent.voice_turn(audio(wav_bytes), conversation_id="c1", validation_ms=1.5)
    meta = result.metadata

    assert result.transcript == "Yaar mujhe kal ki meeting ke baare mein batao"
    assert result.reply_text == "Sure! Kal subah 10 baje meeting hai."  # markdown removed
    assert meta.status == "completed" and meta.errors == []
    assert meta.conversation_id == "c1" and len(meta.request_id) == 32
    assert meta.processing == "upload_and_wait"
    assert set(meta.stages) == {"validation", "transcription", "llm", "tts"}
    assert all(s.status == "ok" for s in meta.stages.values())
    assert meta.stages["tts"].provider_latency_ms == 120.0
    assert meta.total_ms is not None
    assert meta.language.utterance == meta.language.reply == "hinglish"
    assert meta.input_audio_seconds == 0.5
    assert meta.usage.llm_total_tokens == 50
    assert meta.usage.tts_chars_billed == len(result.reply_text)
    assert meta.providers.stt == "fake-stt" and meta.providers.tts_voice_id == "v_hg"
    # The Hinglish reply is spoken by the configured Hinglish voice and stored for replay.
    assert fake_tts.calls == [(result.reply_text, "v_hg")]
    assert result.speech is not None and result.speech.stored is not None


async def test_every_turn_gets_a_unique_request_id(agent: VoiceAgent) -> None:
    ids = {(await agent.text_turn("Hello", conversation_id="c", synthesize=False)).request_id for _ in range(3)}
    assert len(ids) == 3


async def test_turns_are_logged_without_text(
    agent: VoiceAgent, pipeline_log: JsonlLog[PipelineMetadata], wav_bytes: bytes
) -> None:
    await agent.voice_turn(audio(wav_bytes), conversation_id="c")
    [record] = await pipeline_log.read()
    raw = pipeline_log.path.read_text(encoding="utf-8")
    assert record.status == "completed"
    assert "Hello there" not in raw and "How can I help" not in raw


async def test_history_is_carried_into_the_next_turn(agent: VoiceAgent, fake_llm: FakeLLM) -> None:
    first = await agent.text_turn("My name is Asha", synthesize=False)
    await agent.text_turn("What is my name?", conversation_id=first.conversation_id, synthesize=False)
    assert [m.content for m in fake_llm.calls[1][1:]] == ["My name is Asha", fake_llm.reply, "What is my name?"]


async def test_empty_transcript_raises_no_speech_and_is_logged(
    agent: VoiceAgent, fake_stt: FakeSTT, fake_llm: FakeLLM, pipeline_log, wav_bytes: bytes
) -> None:
    fake_stt.text = "   "
    with pytest.raises(NoSpeechDetectedError):
        await agent.voice_turn(audio(wav_bytes))
    assert fake_llm.calls == []
    [record] = await pipeline_log.read()
    assert record.status == "failed" and record.errors[0].code == "no_speech_detected"


async def test_llm_failure_keeps_the_transcript(
    agent: VoiceAgent, fake_llm: FakeLLM, fake_tts: FakeTTS, wav_bytes: bytes
) -> None:
    fake_llm.fail = True
    result = await agent.voice_turn(audio(wav_bytes), conversation_id="c")
    assert result.status == "failed"
    assert result.transcript == "Hello there"
    assert result.reply_text is None
    assert result.metadata.stages["llm"].status == "error"
    assert result.metadata.stages["tts"].status == "skipped"
    error = result.metadata.errors[0]
    assert (error.stage, error.code, error.retryable) == ("llm", "provider_unavailable", True)
    assert fake_tts.calls == []
    assert await agent.conversations.memory.turns("c") == []  # retry will not duplicate


async def test_tts_failure_returns_reply_text(
    fake_stt: FakeSTT, fake_llm: FakeLLM, wav_bytes: bytes, tmp_path
) -> None:
    agent = VoiceAgent(
        stt=fake_stt, conversations=make_conversations(fake_llm), speech=make_speech(FakeTTS(fail=True), tmp_path)
    )
    result = await agent.voice_turn(audio(wav_bytes), conversation_id="c")
    assert result.status == "partial"
    assert result.reply_text == fake_llm.reply
    assert result.metadata.errors[0].stage == "tts"
    turns = await agent.conversations.memory.turns("c")
    assert [t.role for t in turns] == ["user", "assistant"]  # the exchange is kept


async def test_stt_failure_raises_and_is_logged(
    fake_llm: FakeLLM, speech, pipeline_log, wav_bytes: bytes
) -> None:
    class DownSTT(SpeechToTextService):
        name = "down"

        async def transcribe(self, audio):
            raise ProviderUnavailableError("Valmiki timed out", provider="Sonex Valmiki")

    agent = VoiceAgent(stt=DownSTT(), conversations=make_conversations(fake_llm), speech=speech, log=pipeline_log)
    with pytest.raises(ProviderUnavailableError):
        await agent.voice_turn(audio(wav_bytes))
    [record] = await pipeline_log.read()
    assert record.stages["transcription"].status == "error"
    assert record.errors[0].provider == "Sonex Valmiki"


async def test_text_only_turn_skips_tts(agent: VoiceAgent, fake_tts: FakeTTS) -> None:
    result = await agent.text_turn("नमस्ते", synthesize=False)
    assert result.metadata.stages["transcription"].status == "skipped"
    assert result.metadata.stages["tts"].status == "skipped"
    assert result.metadata.language.reply == "hi"
    assert fake_tts.calls == []


async def test_missing_stt_raises_configuration_error(fake_llm: FakeLLM, wav_bytes: bytes) -> None:
    agent = VoiceAgent(stt=None, conversations=make_conversations(fake_llm), speech=None)
    with pytest.raises(ConfigurationError, match="Speech-to-text"):
        await agent.voice_turn(audio(wav_bytes))


async def test_stages_are_independently_usable(agent: VoiceAgent, wav_bytes: bytes) -> None:
    transcript = await agent.transcribe(audio(wav_bytes))
    assert transcript.text == "Hello there"
    reply = await agent.conversations.respond(transcript.text)
    assert reply.text
    speech = await agent.synthesize(reply.text)
    assert speech.result.audio
