"""Run a speech-to-text call and capture it as a structured experiment record."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from app.audio.validation import AudioInput
from app.core.errors import (
    ConfigurationError,
    ProviderAuthError,
    ProviderError,
    ProviderQuotaError,
    VoiceAgentError,
)
from app.evaluation.experiments import (
    AccuracyInfo,
    AudioInfo,
    ErrorInfo,
    ExperimentLog,
    LanguageInfo,
    LatencyInfo,
    SttExperimentRecord,
    TestCategory,
    TranscriptionInfo,
)
from app.evaluation.metrics import character_error_rate, word_error_rate
from app.language.detector import Language, detect_language
from app.language.normalizer import normalize_text
from app.services.stt.base import SpeechToTextService

logger = logging.getLogger(__name__)

# Setup problems are not experiment results: they are raised instead of recorded.
_SETUP_ERRORS = (ConfigurationError, ProviderAuthError, ProviderQuotaError)


class SttExperimentRunner:
    """Transcribes audio and appends an :class:`SttExperimentRecord` to the log."""

    def __init__(
        self, stt: SpeechToTextService, log: ExperimentLog, *, experiment: str = "valmiki-stt"
    ) -> None:
        self._stt = stt
        self._log = log
        self.experiment = experiment

    async def run(
        self,
        audio: AudioInput,
        *,
        category: TestCategory = TestCategory.OTHER,
        reference_text: str | None = None,
        expected_language: Language | None = None,
        tags: Iterable[str] = (),
        notes: str | None = None,
    ) -> SttExperimentRecord:
        """Transcribe ``audio`` and record the outcome, success or failure.

        Provider and audio errors (timeouts, rate limits, rejected audio) become
        ``status="error"`` records, because they are results worth analysing.

        Raises:
            ConfigurationError, ProviderAuthError, ProviderQuotaError: the experiment
                cannot run at all; nothing is recorded.
        """
        reference = normalize_text(reference_text) if reference_text else None
        record_fields = {
            "experiment": self.experiment,
            "category": category,
            "tags": sorted({t.strip() for t in tags if t.strip()}),
            "notes": notes,
            "audio": AudioInfo.from_audio(audio),
            "reference_text": reference,
        }

        try:
            result = await self._stt.transcribe(audio)
        except _SETUP_ERRORS:
            raise
        except VoiceAgentError as exc:
            logger.warning("Experiment transcription failed: %s", exc.code)
            record = SttExperimentRecord(
                status="error",
                error=ErrorInfo(
                    code=exc.code,
                    message=exc.message,
                    upstream_status=exc.upstream_status if isinstance(exc, ProviderError) else None,
                ),
                **record_fields,
            )
        else:
            text = normalize_text(result.text)
            detection = detect_language(text)
            record = SttExperimentRecord(
                status="ok",
                transcription=TranscriptionInfo(
                    text=text,
                    speech_detected=bool(text),
                    model=result.model,
                    provider=result.provider,
                    request_id=result.request_id,
                    duration_seconds=result.duration_seconds,
                    seconds_billed=result.seconds_billed,
                    provider_metadata=result.provider_metadata,
                ),
                language=LanguageInfo(
                    detected=detection.language.value,
                    confidence=detection.confidence,
                    source="provider" if result.provider_language else "heuristic",
                    provider_language=result.provider_language,
                    expected=expected_language.value if expected_language else None,
                    matches_expected=(
                        detection.language is expected_language if expected_language else None
                    ),
                    devanagari_ratio=detection.devanagari_ratio,
                    romanized_hindi_ratio=detection.romanized_hindi_ratio,
                ),
                accuracy=(
                    AccuracyInfo(
                        wer=round(word_error_rate(reference, text), 4),
                        cer=round(character_error_rate(reference, text), 4),
                    )
                    if reference
                    else None
                ),
                latency=LatencyInfo(
                    api_ms=result.latency_ms,
                    total_ms=result.total_latency_ms,
                    attempts=result.attempts,
                    real_time_factor=result.real_time_factor,
                ),
                **record_fields,
            )

        await self._log.append(record)
        return record
