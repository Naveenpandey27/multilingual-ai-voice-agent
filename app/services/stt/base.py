"""Speech-to-text interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.audio.validation import AudioInput


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Provider-neutral transcription output plus request metadata."""

    text: str
    duration_seconds: float
    model: str
    provider: str
    request_id: str | None = None
    seconds_billed: float | None = None
    # Language reported by the provider itself. Sonex Valmiki does not currently return
    # one, so this stays None and the app falls back to its own detector.
    provider_language: str | None = None
    # Round-trip time of the successful API call, in milliseconds.
    latency_ms: float | None = None
    # Wall-clock time including failed attempts and retry backoff.
    total_latency_ms: float | None = None
    attempts: int = 1
    # Response fields not in the documented schema, kept verbatim (never guessed at).
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    # Original format when the audio had to be converted to WAV before the provider
    # accepted it (see ValmikiService); None when the original was sent as is.
    converted_from: str | None = None

    @property
    def speech_detected(self) -> bool:
        """``False`` when the provider recognised no speech (empty transcript)."""
        return bool(self.text.strip())

    @property
    def real_time_factor(self) -> float | None:
        """API latency divided by audio duration (below 1.0 is faster than real time)."""
        if not self.latency_ms or not self.duration_seconds:
            return None
        return round(self.latency_ms / 1000 / self.duration_seconds, 3)


class SpeechToTextService(ABC):
    """Converts a validated audio clip to text."""

    name: str = "stt"

    @abstractmethod
    async def transcribe(self, audio: AudioInput) -> TranscriptionResult:
        """Transcribe ``audio``. An empty ``text`` means no speech was recognised.

        Raises:
            AudioValidationError: the provider could not use the audio.
            ProviderError: the provider failed after retries.
        """
