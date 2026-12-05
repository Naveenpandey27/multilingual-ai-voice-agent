"""Convert compressed audio (MP3, M4A, AAC, OGG/Opus, WebM, FLAC) to 16 kHz mono WAV.

Used as a fallback when a speech-to-text provider rejects a compressed file it should
be able to read: WAV (PCM) is the format every provider decodes. Decoding uses PyAV,
whose wheels bundle FFmpeg, so no system FFmpeg install is needed.

Safety: decoding stops as soon as the audio passes ``max_seconds`` (a tiny compressed
file can expand to hours of audio), and the WAV must fit the provider's size limit.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import wave

from app.audio.validation import AudioFormat, AudioInput
from app.core.errors import AudioTooLargeError, AudioValidationError

# PyAV is optional (without it the fallback is unavailable) and is imported only when a
# conversion is actually needed: importing FFmpeg slows startup on small CPU shares.
_AV_INSTALLED = importlib.util.find_spec("av") is not None

SAMPLE_RATE = 16000  # speech recognition does not need more; keeps the WAV small
BYTES_PER_SECOND = SAMPLE_RATE * 2  # mono, 16-bit


def transcoding_available() -> bool:
    return _AV_INSTALLED


def _decode_to_pcm(data: bytes, max_seconds: float) -> bytes:
    import av
    limit = int(max_seconds * BYTES_PER_SECOND)
    pcm = bytearray()
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                raise AudioValidationError("The file contains no audio track.")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    pcm += bytes(out.planes[0])[: out.samples * 2]
                if len(pcm) > limit:
                    raise AudioTooLargeError(f"The audio is longer than {max_seconds:.0f} seconds.")
            for out in resampler.resample(None):  # flush
                pcm += bytes(out.planes[0])[: out.samples * 2]
    except (AudioValidationError, AudioTooLargeError):
        raise
    except Exception as exc:  # noqa: BLE001 - FFmpeg raises many error types for bad input
        raise AudioValidationError("The audio file could not be decoded.") from exc
    if not pcm:
        raise AudioValidationError("The audio file contains no decodable sound.")
    return bytes(pcm)


def _wav_bytes(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def convert_to_wav_sync(audio: AudioInput, *, max_seconds: float, max_bytes: int) -> AudioInput:
    """Decode ``audio`` and return it as a 16 kHz mono 16-bit WAV :class:`AudioInput`.

    Raises:
        AudioValidationError: the file cannot be decoded or has no audio.
        AudioTooLargeError: longer than ``max_seconds``, or the WAV exceeds ``max_bytes``.
        RuntimeError: PyAV is not installed.
    """
    if not _AV_INSTALLED:
        raise RuntimeError("Audio conversion needs PyAV: pip install av")
    pcm = _decode_to_pcm(audio.data, max_seconds)
    wav = _wav_bytes(pcm)
    seconds = len(pcm) / BYTES_PER_SECOND
    if len(wav) > max_bytes:
        raise AudioTooLargeError(
            f"After conversion to WAV the audio is {len(wav) / 1_048_576:.1f} MB, over the "
            f"{max_bytes / 1_048_576:.0f} MB limit. Send a shorter clip (about "
            f"{max_bytes // BYTES_PER_SECOND // 60} minutes at most)."
        )
    stem = audio.filename.rsplit(".", 1)[0] if audio.filename else "audio"
    return AudioInput(
        data=wav,
        format=AudioFormat.WAV,
        filename=f"{stem}.wav",
        duration_seconds=round(seconds, 3),
    )


async def convert_to_wav(audio: AudioInput, *, max_seconds: float, max_bytes: int) -> AudioInput:
    """Async wrapper: decoding is CPU-bound, so it runs in a worker thread."""
    return await asyncio.to_thread(convert_to_wav_sync, audio, max_seconds=max_seconds, max_bytes=max_bytes)
