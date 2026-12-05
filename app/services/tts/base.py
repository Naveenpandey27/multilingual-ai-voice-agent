"""Text-to-speech interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class SynthesisOptions:
    """Per-request audio settings. ``None`` means "use the service default"."""

    output_format: str | None = None
    sample_rate: int | None = None
    speed: float | None = None


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Provider-neutral speech synthesis output plus request metadata."""

    audio: bytes
    content_type: str
    output_format: str
    provider: str
    sample_rate: int | None = None
    request_id: str | None = None
    chars_billed: int | None = None
    voice_id: str | None = None  # the voice that was requested (None = provider default)
    voice_fallback: bool = False  # provider ignored voice_id and used its default
    voice_fallback_reason: str | None = None
    duration_seconds: float | None = None  # known for WAV output only
    endpoint: str | None = None  # which provider endpoint produced the audio
    latency_ms: float | None = None  # round-trip of the successful request
    total_latency_ms: float | None = None  # including retries and backoff
    attempts: int = 1


@dataclass(slots=True)
class SpeechStream:
    """An open streaming synthesis response. Always ``aclose()`` it (or use ``async with``)."""

    chunks: AsyncIterator[bytes]
    content_type: str
    sample_rate: int | None
    provider: str
    request_id: str | None = None
    chars_billed: int | None = None
    voice_id: str | None = None
    voice_fallback: bool = False
    headers_latency_ms: float | None = None  # time until response headers arrived
    _close: Callable[[], Awaitable[None]] | None = None

    async def aclose(self) -> None:
        if self._close is not None:
            await self._close()

    async def __aenter__(self) -> SpeechStream:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    """A selectable voice."""

    id: str
    name: str
    language: str | None = None  # the speaker's native language (sets the accent)
    gender: str | None = None
    type: str | None = None
    preview_url: str | None = None
    tags: list[str] = field(default_factory=list)


class TextToSpeechService(ABC):
    """Converts text to audio."""

    name: str = "tts"
    max_chars: int = 5000

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
    ) -> SynthesisResult:
        """Synthesize ``text`` into a complete audio file.

        Raises:
            EmptyTextError: ``text`` is empty.
            TextTooLongError: ``text`` exceeds :attr:`max_chars`.
            ProviderError: the provider failed after retries.
        """

    async def open_stream(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
    ) -> SpeechStream:
        """Start streaming synthesis. Optional capability."""
        raise NotImplementedError(f"{self.name} does not support streaming")

    async def list_voices(self) -> list[VoiceInfo]:
        """Voices available for :meth:`synthesize`. Providers without a catalogue return ``[]``."""
        return []
