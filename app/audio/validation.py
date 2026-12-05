"""Validate uploaded audio before it is sent to a speech-to-text provider.

The format is detected from the file's magic bytes, not from the client-supplied
filename or Content-Type, which can be wrong. Limits default to the ones documented for
Sonex ``POST /v1/transcribe`` (10 MB, 10 minutes).
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath

from app.core.errors import AudioTooLargeError, AudioValidationError, UnsupportedAudioFormatError

MIN_AUDIO_BYTES = 128


class AudioFormat(StrEnum):
    """Audio containers accepted by Sonex Valmiki."""

    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    OGG = "ogg"  # includes Opus-in-Ogg
    WEBM = "webm"
    AAC = "aac"
    M4A = "m4a"


CONTENT_TYPES: dict[AudioFormat, str] = {
    AudioFormat.WAV: "audio/wav",
    AudioFormat.MP3: "audio/mpeg",
    AudioFormat.FLAC: "audio/flac",
    AudioFormat.OGG: "audio/ogg",
    AudioFormat.WEBM: "audio/webm",
    AudioFormat.AAC: "audio/aac",
    AudioFormat.M4A: "audio/mp4",
}


@dataclass(frozen=True, slots=True)
class AudioInput:
    """A validated audio clip ready to send to a speech-to-text service."""

    data: bytes
    format: AudioFormat
    filename: str
    duration_seconds: float | None = None

    @property
    def content_type(self) -> str:
        """MIME type matching the detected format."""
        return CONTENT_TYPES[self.format]

    @property
    def size_bytes(self) -> int:
        """Size of the audio payload in bytes."""
        return len(self.data)


def sniff_format(data: bytes) -> AudioFormat | None:
    """Detect the audio container from its leading magic bytes.

    Returns ``None`` when the format is not recognised.
    """
    head = data[:12]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return AudioFormat.WAV
    if head[:4] == b"fLaC":
        return AudioFormat.FLAC
    if head[:4] == b"OggS":
        return AudioFormat.OGG
    if head[:4] == b"\x1a\x45\xdf\xa3":  # EBML header (WebM / Matroska)
        return AudioFormat.WEBM
    if head[4:8] == b"ftyp":  # ISO base media (M4A / MP4 audio)
        return AudioFormat.M4A
    if head[:3] == b"ID3":
        return AudioFormat.MP3
    if len(head) >= 2 and head[0] == 0xFF:
        if head[1] & 0xF6 == 0xF0:  # ADTS sync word with layer bits 00
            return AudioFormat.AAC
        if head[1] & 0xE0 == 0xE0:  # MPEG audio frame sync
            return AudioFormat.MP3
    return None


def wav_duration_seconds(data: bytes) -> float | None:
    """Return the duration of a WAV file, or ``None`` if the header cannot be parsed."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate = wav.getframerate()
            return wav.getnframes() / rate if rate else None
    except (wave.Error, EOFError, ValueError):
        return None


def _safe_filename(filename: str | None, audio_format: AudioFormat) -> str:
    """Strip any path components and force an extension that matches the real format."""
    stem = PurePath(filename).stem if filename else ""
    stem = "".join(ch for ch in stem if ch.isalnum() or ch in "-_")[:64] or "audio"
    return f"{stem}.{audio_format.value}"


def validate_audio(
    data: bytes,
    *,
    filename: str | None = None,
    max_bytes: int,
    max_seconds: float,
) -> AudioInput:
    """Validate raw audio bytes and wrap them in an :class:`AudioInput`.

    Raises:
        AudioValidationError: the audio is empty or too short to contain speech.
        AudioTooLargeError: the audio exceeds ``max_bytes`` or ``max_seconds``.
        UnsupportedAudioFormatError: the container is not recognised.
    """
    if not data:
        raise AudioValidationError("The audio file is empty.")
    if len(data) > max_bytes:
        raise AudioTooLargeError(f"Audio is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    if len(data) < MIN_AUDIO_BYTES:
        raise AudioValidationError("The audio is too short to contain speech.")

    audio_format = sniff_format(data)
    if audio_format is None:
        supported = ", ".join(f.value.upper() for f in AudioFormat)
        raise UnsupportedAudioFormatError(f"Unrecognised audio format. Supported: {supported}.")

    duration = wav_duration_seconds(data) if audio_format is AudioFormat.WAV else None
    if duration is not None and duration > max_seconds:
        raise AudioTooLargeError(f"Audio is longer than the {max_seconds:.0f} second limit.")

    return AudioInput(
        data=data,
        format=audio_format,
        filename=_safe_filename(filename, audio_format),
        duration_seconds=duration,
    )
