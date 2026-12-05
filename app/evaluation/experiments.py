"""Structured speech-to-text experiment records.

Each transcription run becomes one :class:`SttExperimentRecord`, appended as a JSON line
to a log file. JSONL is append-only, diff-friendly and loads directly into pandas
(``pd.read_json(path, lines=True)``). Audio itself is never stored, only its SHA-256.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.audio.validation import AudioInput


class TestCategory(StrEnum):
    """What a recording is meant to exercise. Use ``tags`` for secondary traits."""

    __test__ = False  # not a pytest test class

    ENGLISH = "english"
    HINDI = "hindi"
    HINGLISH = "hinglish"
    CODE_SWITCHING = "code_switching"
    SHORT = "short"
    LONG = "long"
    NOISY = "noisy"
    ACCENT = "accent"
    SPEED = "speed"
    OTHER = "other"


class AudioInfo(BaseModel):
    filename: str
    format: str
    size_bytes: int
    sha256: str = Field(description="Fingerprint for de-duplication; the audio is not stored.")
    local_duration_seconds: float | None = Field(
        default=None, description="Parsed from the WAV header when available."
    )

    @classmethod
    def from_audio(cls, audio: AudioInput) -> AudioInfo:
        return cls(
            filename=audio.filename,
            format=audio.format.value,
            size_bytes=audio.size_bytes,
            sha256=hashlib.sha256(audio.data).hexdigest(),
            local_duration_seconds=audio.duration_seconds,
        )


class TranscriptionInfo(BaseModel):
    text: str
    speech_detected: bool
    model: str
    provider: str
    request_id: str | None = None
    duration_seconds: float
    seconds_billed: float | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class LanguageInfo(BaseModel):
    detected: str = Field(description="hi, en, hinglish or unknown")
    confidence: float
    source: Literal["provider", "heuristic"] = Field(
        description="'heuristic' = our script/lexicon detector; Valmiki returns no language."
    )
    provider_language: str | None = None
    expected: str | None = None
    matches_expected: bool | None = None
    devanagari_ratio: float
    romanized_hindi_ratio: float


class AccuracyInfo(BaseModel):
    wer: float = Field(description="Word error rate against reference_text (0 = perfect).")
    cer: float = Field(description="Character error rate; more robust for Hindi/Hinglish.")


class LatencyInfo(BaseModel):
    api_ms: float | None = Field(description="Round-trip of the successful Valmiki call.")
    total_ms: float | None = Field(description="Including failed attempts and retry backoff.")
    attempts: int
    real_time_factor: float | None = Field(
        default=None, description="api_ms / audio duration; < 1 is faster than real time."
    )


class ErrorInfo(BaseModel):
    code: str
    message: str
    upstream_status: int | None = None


class SttExperimentRecord(BaseModel):
    """One transcription attempt and everything needed to evaluate it."""

    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    experiment: str
    status: Literal["ok", "error"]
    category: TestCategory
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    audio: AudioInfo
    reference_text: str | None = None
    transcription: TranscriptionInfo | None = None
    language: LanguageInfo | None = None
    accuracy: AccuracyInfo | None = None
    latency: LatencyInfo | None = None
    error: ErrorInfo | None = None


class ExperimentLog:
    """Append-only JSONL store of experiment records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = asyncio.Lock()

    def _append_sync(self, record: SttExperimentRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")

    def _read_sync(self) -> list[SttExperimentRecord]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [SttExperimentRecord.model_validate_json(line) for line in handle if line.strip()]

    async def append(self, record: SttExperimentRecord) -> None:
        async with self._lock:
            await asyncio.to_thread(self._append_sync, record)

    async def read(
        self,
        *,
        experiment: str | None = None,
        category: TestCategory | None = None,
        limit: int | None = None,
    ) -> list[SttExperimentRecord]:
        """Records in insertion order, optionally filtered; ``limit`` keeps the newest."""
        records = await asyncio.to_thread(self._read_sync)
        records = [
            r
            for r in records
            if (experiment is None or r.experiment == experiment)
            and (category is None or r.category == category)
        ]
        return records[-limit:] if limit else records


# --- Summary statistics -------------------------------------------------------------------
class GroupSummary(BaseModel):
    records: int
    ok: int
    errors: int
    no_speech: int
    mean_wer: float | None
    mean_cer: float | None
    language_accuracy: float | None = Field(description="Share matching expected_language.")
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    mean_real_time_factor: float | None
    audio_seconds: float
    seconds_billed: float


class ExperimentSummary(BaseModel):
    overall: GroupSummary
    by_category: dict[str, GroupSummary]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _summarize_group(records: list[SttExperimentRecord]) -> GroupSummary:
    ok = [r for r in records if r.status == "ok" and r.transcription]
    latencies = [r.latency.api_ms for r in ok if r.latency and r.latency.api_ms is not None]
    language_checks = [
        r.language.matches_expected
        for r in ok
        if r.language and r.language.matches_expected is not None
    ]
    return GroupSummary(
        records=len(records),
        ok=len(ok),
        errors=len(records) - len(ok),
        no_speech=sum(1 for r in ok if not r.transcription.speech_detected),
        mean_wer=_mean([r.accuracy.wer for r in ok if r.accuracy]),
        mean_cer=_mean([r.accuracy.cer for r in ok if r.accuracy]),
        language_accuracy=_mean([1.0 if hit else 0.0 for hit in language_checks]),
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        mean_real_time_factor=_mean(
            [r.latency.real_time_factor for r in ok if r.latency and r.latency.real_time_factor]
        ),
        audio_seconds=round(sum(r.transcription.duration_seconds for r in ok), 2),
        seconds_billed=round(sum(r.transcription.seconds_billed or 0 for r in ok), 2),
    )


def summarize(records: list[SttExperimentRecord]) -> ExperimentSummary:
    """Aggregate accuracy, language-detection and latency statistics."""
    by_category: dict[str, list[SttExperimentRecord]] = {}
    for record in records:
        by_category.setdefault(record.category.value, []).append(record)
    return ExperimentSummary(
        overall=_summarize_group(records),
        by_category={name: _summarize_group(group) for name, group in sorted(by_category.items())},
    )


def records_to_jsonl(records: list[SttExperimentRecord]) -> str:
    """Serialize records as JSON lines (for export endpoints)."""
    return "".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in records)
