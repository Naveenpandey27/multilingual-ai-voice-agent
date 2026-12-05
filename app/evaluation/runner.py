"""Run evaluation stages against the real services and record measured results.

Every value written here is measured during the run or copied verbatim from a provider
response. Nothing is estimated or filled in: a failed call is recorded as an error with
no latency. Human judgements (relevance, pronunciation, naturalness) are *not* produced
here; they go into a separate ratings sheet (see :mod:`app.evaluation.report`).

Run layout (``data/eval/runs/<run_id>/``)::

    manifest.json    configuration, dataset fingerprint, providers, timestamps
    tts.jsonl        one record per synthesized sample (audio preparation)
    stt.jsonl        one record per transcribed sample
    llm.jsonl        one record per conversation turn
    e2e.jsonl        one record per full voice turn
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.audio.validation import validate_audio
from app.conversation.manager import ConversationManager
from app.core.errors import VoiceAgentError
from app.core.jsonl import JsonlLog
from app.evaluation.dataset import (
    HUMAN_AUDIO_DIR,
    SYNTHETIC_AUDIO_DIR,
    AudioSource,
    Scenario,
    Utterance,
    VerificationLog,
    find_audio,
)
from app.evaluation.scoring import TranscriptScore, score_transcript
from app.language.detector import Language, detect_language
from app.pipeline.metadata import PipelineMetadata
from app.pipeline.voice_agent import VoiceAgent
from app.services.tts.base import SynthesisOptions

RUNS_DIR = Path("data/eval/runs")
EVAL_WAV = SynthesisOptions(output_format="wav", sample_rate=16000)
LIMITATION_PHRASES = (
    "can't", "cannot", "can not", "don't have", "do not have", "not able", "unable", "no access",
    "real-time", "real time", "live data", "latest", "check a", "weather app", "website",
    "नहीं कर सकता", "नहीं कर सकती", "उपलब्ध नहीं", "जानकारी नहीं", "पहुंच नहीं", "पहुँच नहीं",
    "nahi kar sakta", "nahi kar sakti", "access nahi",
)
Status = Literal["ok", "error"]


def now() -> datetime:
    return datetime.now(UTC)


class ErrorInfo(BaseModel):
    code: str
    message: str

    @classmethod
    def of(cls, exc: Exception) -> ErrorInfo:
        if isinstance(exc, VoiceAgentError):
            return cls(code=exc.code, message=exc.message)
        return cls(code=type(exc).__name__, message=str(exc)[:300])


# --- Records ------------------------------------------------------------------------------
class TtsRecord(BaseModel):
    run_id: str
    sample_id: str
    language: str
    status: Status
    chars: int
    voice_id: str | None = None
    voice_name: str | None = None
    voice_native_language: str | None = None
    latency_ms: float | None = None
    attempts: int | None = None
    chars_billed: int | None = None
    duration_seconds: float | None = None
    spoken_chars_per_second: float | None = None
    provider: str | None = None
    error: ErrorInfo | None = None
    created_at: datetime = Field(default_factory=now)


class SttRecord(BaseModel):
    run_id: str
    sample_id: str
    language: str
    category: str
    features: list[str]
    length_bucket: str
    audio_kind: str | None
    audio_voice: str | None = None
    audio_seconds: float | None = None
    reference_status: str
    status: Status
    prediction: str | None = None
    detected_language: str | None = None
    score: TranscriptScore | None = None
    latency_ms: float | None = None
    total_latency_ms: float | None = None
    attempts: int | None = None
    seconds_billed: float | None = None
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None
    error: ErrorInfo | None = None
    created_at: datetime = Field(default_factory=now)


class LlmRecord(BaseModel):
    run_id: str
    scenario_id: str
    turn_index: int
    scenario_language: str
    user: str
    reply: str | None = None
    raw_reply: str | None = None
    status: Status
    expected_language: str | None = None
    decided_language: str | None = None
    reply_language_detected: str | None = None
    checks: dict[str, bool] = Field(default_factory=dict)
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    formatting_changes: list[str] = Field(default_factory=list)
    sentences: int | None = None
    provider: str | None = None
    model: str | None = None
    error: ErrorInfo | None = None
    created_at: datetime = Field(default_factory=now)


class E2ERecord(BaseModel):
    run_id: str
    sample_id: str
    language: str
    audio_kind: str | None
    transcript: str | None = None
    reply: str | None = None
    pipeline: PipelineMetadata | None = None
    error: ErrorInfo | None = None
    created_at: datetime = Field(default_factory=now)

    @property
    def status(self) -> str:
        return self.pipeline.status if self.pipeline else "failed"


class RunManifest(BaseModel):
    run_id: str
    created_at: datetime = Field(default_factory=now)
    dataset: dict[str, str] = Field(default_factory=dict)
    providers: dict[str, str | None] = Field(default_factory=dict)
    stages: dict[str, dict[str, Any]] = Field(default_factory=dict)
    notes: str = ""


# --- Run directory ------------------------------------------------------------------------
class EvaluationRun:
    """A directory holding one evaluation run's raw, measured results."""

    def __init__(self, run_id: str | None = None, root: Path = RUNS_DIR) -> None:
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tts = JsonlLog(self.dir / "tts.jsonl", TtsRecord)
        self.stt = JsonlLog(self.dir / "stt.jsonl", SttRecord)
        self.llm = JsonlLog(self.dir / "llm.jsonl", LlmRecord)
        self.e2e = JsonlLog(self.dir / "e2e.jsonl", E2ERecord)
        self.manifest_path = self.dir / "manifest.json"

    def manifest(self) -> RunManifest:
        if self.manifest_path.is_file():
            return RunManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))
        return RunManifest(run_id=self.run_id)

    def record_stage(self, stage: str, **info: Any) -> None:
        manifest = self.manifest()
        manifest.stages[stage] = {"finished_at": now().isoformat(), **info}
        self.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    def update_manifest(self, **fields: Any) -> None:
        manifest = self.manifest()
        for key, value in fields.items():
            current = getattr(manifest, key)
            setattr(manifest, key, current | value if isinstance(current, dict) else value)
        self.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


# --- Stages -------------------------------------------------------------------------------
async def prepare_audio(
    agent: VoiceAgent,
    run: EvaluationRun,
    samples: Sequence[Utterance],
    *,
    audio_dir: Path = SYNTHETIC_AUDIO_DIR,
    human_dir: Path = HUMAN_AUDIO_DIR,
    overwrite: bool = False,
) -> list[TtsRecord]:
    """Synthesize the reference of each sample that has no audio yet, with the configured
    native voice for its language. Doubles as the TTS evaluation (latency, completeness)."""
    if agent.speech is None:
        raise RuntimeError("Text-to-speech is not configured (SONEX_API_KEY).")
    audio_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for sample in samples:
        existing = find_audio(sample.sample_id, human_dir=human_dir, synthetic_dir=audio_dir)
        if existing and not overwrite:
            continue
        record = TtsRecord(run_id=run.run_id, sample_id=sample.sample_id, language=sample.language, status="ok", chars=len(sample.reference))
        try:
            generated = await agent.speech.generate(
                sample.reference, language=sample.language, options=EVAL_WAV, context="evaluation", persist=False
            )
        except VoiceAgentError as exc:
            record.status, record.error = "error", ErrorInfo.of(exc)
        else:
            r, voice = generated.result, generated.voice
            path = audio_dir / f"{sample.sample_id}.wav"
            path.write_bytes(r.audio)
            source = AudioSource(
                sample_id=sample.sample_id, path=str(path), kind="panini_synthetic",
                sha256=hashlib.sha256(r.audio).hexdigest(),
                voice_id=voice.voice_id, voice_name=voice.voice.name if voice.voice else None,
            )
            (audio_dir / f"{sample.sample_id}.json").write_text(source.model_dump_json(indent=2), encoding="utf-8")
            record.voice_id, record.voice_name = voice.voice_id, source.voice_name
            record.voice_native_language = voice.voice.language if voice.voice else None
            record.latency_ms, record.attempts = r.latency_ms, r.attempts
            record.chars_billed, record.duration_seconds, record.provider = r.chars_billed, r.duration_seconds, r.provider
            if r.duration_seconds:
                record.spoken_chars_per_second = round(len(sample.reference) / r.duration_seconds, 2)
        await run.tts.append(record)
        records.append(record)
    return records


async def evaluate_stt(
    agent: VoiceAgent,
    run: EvaluationRun,
    samples: Sequence[Utterance],
    *,
    verification: VerificationLog | None = None,
    max_audio_bytes: int = 10 * 1024 * 1024,
    human_dir: Path = HUMAN_AUDIO_DIR,
    synthetic_dir: Path = SYNTHETIC_AUDIO_DIR,
) -> list[SttRecord]:
    """Transcribe each sample's audio and score it against its reference."""
    verification = verification or VerificationLog.load()
    records = []
    for sample in samples:
        source = find_audio(sample.sample_id, human_dir=human_dir, synthetic_dir=synthetic_dir)
        record = SttRecord(
            run_id=run.run_id, sample_id=sample.sample_id, language=sample.language, category=sample.category,
            features=sample.features, length_bucket=sample.length_bucket,
            audio_kind=source.kind if source else None, audio_voice=source.voice_name if source else None,
            reference_status=verification.status(sample.sample_id, source.sha256 if source else None),
            status="ok",
        )
        if source is None:
            record.status = "error"
            record.error = ErrorInfo(code="missing_audio", message="No recording or synthetic audio for this sample.")
        else:
            try:
                audio = validate_audio(Path(source.path).read_bytes(), filename=Path(source.path).name, max_bytes=max_audio_bytes, max_seconds=600)
                result = await agent.transcribe(audio)
            except VoiceAgentError as exc:
                record.status, record.error = "error", ErrorInfo.of(exc)
            else:
                t = result.transcription
                record.prediction = result.text
                record.detected_language = result.language.language.value
                record.score = score_transcript(sample.language, sample.reference, result.text, sample.reference_native)
                record.audio_seconds = t.duration_seconds or audio.duration_seconds
                record.latency_ms, record.total_latency_ms, record.attempts = t.latency_ms, t.total_latency_ms, t.attempts
                record.seconds_billed, record.provider, record.model, record.request_id = t.seconds_billed, t.provider, t.model, t.request_id
        await run.stt.append(record)
        records.append(record)
    return records


def _compatible(expected: str | None, detected: Language) -> bool:
    if expected is None:
        return True
    ok = {
        "en": {Language.ENGLISH},
        "hi": {Language.HINDI, Language.HINGLISH},
        "hinglish": {Language.HINGLISH, Language.HINDI},
    }
    return detected in ok.get(expected, set())


async def evaluate_llm(
    conversations: ConversationManager, run: EvaluationRun, scenarios: Sequence[Scenario]
) -> list[LlmRecord]:
    """Play each scenario as a fresh conversation and apply its objective checks."""
    records = []
    for scenario in scenarios:
        conversation = await conversations.memory.create(f"eval-{run.run_id}-{scenario.scenario_id}"[:64])
        for index, turn in enumerate(scenario.turns):
            record = LlmRecord(
                run_id=run.run_id, scenario_id=scenario.scenario_id, turn_index=index,
                scenario_language=scenario.language, user=turn.user, status="ok",
                expected_language=turn.expect_language,
            )
            try:
                reply = await conversations.respond(turn.user, conversation_id=conversation.conversation_id)
            except VoiceAgentError as exc:
                record.status, record.error = "error", ErrorInfo.of(exc)
                await run.llm.append(record)
                records.append(record)
                break  # later turns depend on this one
            text = reply.text
            detected = detect_language(text).language
            lowered = text.casefold()
            checks = {
                "language": _compatible(turn.expect_language, detected) and reply.formatted.script not in ("perso_arabic", "other"),
                "max_sentences": reply.formatted.sentences <= turn.max_sentences,
                "no_markdown_or_lists": not {"removed_markdown", "joined_list", "removed_code"} & set(reply.formatted.changes),
            }
            if turn.must_include_any:
                checks["must_include_any"] = any(term.casefold() in lowered for term in turn.must_include_any)
            if turn.expect_question:
                checks["asks_clarification"] = "?" in text
            if turn.admits_limitation:
                checks["admits_limitation"] = any(p in lowered for p in LIMITATION_PHRASES)
            usage = reply.llm.usage
            record.reply, record.raw_reply = text, reply.llm.text
            record.decided_language = reply.language.reply_language.value
            record.reply_language_detected = detected.value
            record.checks = checks
            record.latency_ms, record.finish_reason = reply.llm.latency_ms, reply.llm.finish_reason
            record.prompt_tokens, record.completion_tokens, record.total_tokens = usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
            record.formatting_changes, record.sentences = list(reply.formatted.changes), reply.formatted.sentences
            record.provider, record.model = reply.llm.provider, reply.llm.model
            await run.llm.append(record)
            records.append(record)
    return records


async def evaluate_e2e(
    agent: VoiceAgent,
    run: EvaluationRun,
    samples: Sequence[Utterance],
    *,
    human_dir: Path = HUMAN_AUDIO_DIR,
    synthetic_dir: Path = SYNTHETIC_AUDIO_DIR,
) -> list[E2ERecord]:
    """Full voice turns (each in a new conversation) on the samples' audio."""
    records = []
    for sample in samples:
        source = find_audio(sample.sample_id, human_dir=human_dir, synthetic_dir=synthetic_dir)
        record = E2ERecord(run_id=run.run_id, sample_id=sample.sample_id, language=sample.language, audio_kind=source.kind if source else None)
        if source is None:
            record.error = ErrorInfo(code="missing_audio", message="No audio for this sample.")
        else:
            started = time.perf_counter()
            try:
                data = Path(source.path).read_bytes()
                audio = validate_audio(data, filename=Path(source.path).name, max_bytes=10 * 1024 * 1024, max_seconds=600)
                validation_ms = round((time.perf_counter() - started) * 1000, 1)
                result = await agent.voice_turn(audio, conversation_id=f"eval-e2e-{run.run_id}-{sample.sample_id}"[:64], validation_ms=validation_ms)
            except VoiceAgentError as exc:
                record.error = ErrorInfo.of(exc)
            else:
                record.pipeline = result.metadata
                record.transcript, record.reply = result.transcript, result.reply_text
        await run.e2e.append(record)
        records.append(record)
    return records


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
