"""Experiment records, the JSONL log, summaries and corpus audio tools."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import pytest

from app.audio.validation import AudioInput, validate_audio
from app.core.errors import ProviderAuthError, ProviderRateLimitError
from app.evaluation.audio_tools import add_white_noise, concatenate_wavs, rms
from app.evaluation.experiments import ExperimentLog, TestCategory, summarize
from app.evaluation.stt_experiment import SttExperimentRunner
from app.language import Language
from app.services.stt.base import SpeechToTextService, TranscriptionResult
from tests.conftest import make_wav


class ScriptedSTT(SpeechToTextService):
    name = "scripted"

    def __init__(self, outcome: str | Exception, latency_ms: float = 400.0) -> None:
        self.outcome = outcome
        self.latency_ms = latency_ms

    async def transcribe(self, audio: AudioInput) -> TranscriptionResult:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return TranscriptionResult(
            text=self.outcome,
            duration_seconds=2.0,
            model="valmiki",
            provider="sonex-valmiki",
            request_id="req_1",
            seconds_billed=2.0,
            latency_ms=self.latency_ms,
            total_latency_ms=self.latency_ms + 5,
            attempts=1,
        )


@pytest.fixture
def audio() -> AudioInput:
    return validate_audio(make_wav(2.0), filename="hindi_01.wav", max_bytes=10**7, max_seconds=600)


@pytest.fixture
def log(tmp_path: Path) -> ExperimentLog:
    return ExperimentLog(tmp_path / "exp" / "valmiki.jsonl")


async def test_successful_run_records_everything(audio: AudioInput, log: ExperimentLog) -> None:
    runner = SttExperimentRunner(ScriptedSTT("आज मौसम बहुत अच्छा है।"), log)
    record = await runner.run(
        audio,
        category=TestCategory.HINDI,
        reference_text="आज मौसम बहुत अच्छा है",
        expected_language=Language.HINDI,
        tags=["female", " synthetic ", ""],
        notes="Priya voice",
    )

    assert record.status == "ok"
    assert record.transcription.text == "आज मौसम बहुत अच्छा है।"
    assert record.transcription.request_id == "req_1"
    assert record.language.detected == "hi"
    assert record.language.source == "heuristic"
    assert record.language.matches_expected is True
    assert record.accuracy.wer == 0.0  # the danda is ignored as punctuation
    assert record.accuracy.cer == 0.0
    assert record.latency.api_ms == 400.0
    assert record.latency.real_time_factor == 0.2
    assert record.audio.format == "wav"
    assert len(record.audio.sha256) == 64
    assert record.tags == ["female", "synthetic"]

    stored = await log.read()
    assert [r.record_id for r in stored] == [record.record_id]
    # One JSON object per line; audio bytes are never written.
    line = log.path.read_text(encoding="utf-8").strip()
    assert json.loads(line)["category"] == "hindi"
    assert "RIFF" not in line


async def test_language_mismatch_and_errors_are_measured(audio: AudioInput, log: ExperimentLog) -> None:
    runner = SttExperimentRunner(ScriptedSTT("aaj weather kaisa hai"), log)
    record = await runner.run(
        audio, reference_text="आज मौसम कैसा है", expected_language=Language.HINDI
    )
    assert record.language.detected == "hinglish"
    assert record.language.matches_expected is False
    assert record.accuracy.wer == 1.0  # different script: every word counts as wrong


async def test_provider_failure_is_recorded_not_raised(audio: AudioInput, log: ExperimentLog) -> None:
    error = ProviderRateLimitError("Sonex Valmiki rate limit exceeded", provider="v", upstream_status=429)
    record = await SttExperimentRunner(ScriptedSTT(error), log).run(audio, category=TestCategory.LONG)
    assert record.status == "error"
    assert record.error.code == "provider_rate_limited"
    assert record.error.upstream_status == 429
    assert record.transcription is None
    assert len(await log.read()) == 1


async def test_setup_errors_are_raised_and_not_recorded(audio: AudioInput, log: ExperimentLog) -> None:
    runner = SttExperimentRunner(ScriptedSTT(ProviderAuthError("bad key", provider="v")), log)
    with pytest.raises(ProviderAuthError):
        await runner.run(audio)
    assert await log.read() == []


async def test_log_filters_and_summary(audio: AudioInput, log: ExperimentLog) -> None:
    await SttExperimentRunner(ScriptedSTT("hello world", 300), log).run(
        audio, category=TestCategory.ENGLISH, reference_text="hello world", expected_language=Language.ENGLISH
    )
    await SttExperimentRunner(ScriptedSTT("hello word", 500), log).run(
        audio, category=TestCategory.ENGLISH, reference_text="hello world", expected_language=Language.ENGLISH
    )
    await SttExperimentRunner(ScriptedSTT(""), log, experiment="other").run(
        audio, category=TestCategory.NOISY
    )

    english = await log.read(category=TestCategory.ENGLISH)
    assert len(english) == 2
    assert len(await log.read(experiment="other")) == 1
    assert len(await log.read(limit=1)) == 1

    summary = summarize(await log.read())
    assert summary.overall.records == 3
    assert summary.overall.no_speech == 1
    assert summary.by_category["english"].mean_wer == 0.25
    assert summary.by_category["english"].language_accuracy == 1.0
    assert summary.by_category["english"].latency_p50_ms == 300
    assert summary.by_category["english"].latency_p95_ms == 500
    assert summary.overall.seconds_billed == 6.0


def _duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def _tone(seconds: float = 1.0, rate: int = 16000) -> bytes:
    import math
    import struct

    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(int(seconds * rate))
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buffer.getvalue()


def test_add_white_noise_hits_target_snr() -> None:
    import array

    clean = _tone()
    noisy = add_white_noise(clean, snr_db=10, seed=1)
    assert noisy != clean
    assert add_white_noise(clean, snr_db=10, seed=1) == noisy  # reproducible

    def samples(data: bytes) -> array.array:
        with wave.open(io.BytesIO(data)) as w:
            return array.array("h", w.readframes(w.getnframes()))

    a, b = samples(clean), samples(noisy)
    noise = array.array("h", (y - x for x, y in zip(a, b, strict=True)))
    import math

    measured_snr = 20 * math.log10(rms(a) / rms(noise))
    assert measured_snr == pytest.approx(10, abs=0.5)


def test_concatenate_wavs_adds_gaps() -> None:
    joined = concatenate_wavs([_tone(1.0), _tone(1.0)], gap_seconds=0.5)
    assert _duration(joined) == pytest.approx(2.5, abs=0.01)
