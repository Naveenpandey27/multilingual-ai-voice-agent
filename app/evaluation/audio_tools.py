"""Small dependency-free WAV utilities for building STT test corpora."""

from __future__ import annotations

import array
import io
import math
import random
import sys
import wave


def _read_pcm16(data: bytes) -> tuple[array.array, wave._wave_params]:
    with wave.open(io.BytesIO(data), "rb") as wav:
        params = wav.getparams()
        if params.sampwidth != 2:
            raise ValueError("Only 16-bit PCM WAV is supported")
        samples = array.array("h", wav.readframes(params.nframes))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, params


def _write_pcm16(samples: array.array, params: wave._wave_params) -> bytes:
    if sys.byteorder == "big":
        samples = array.array("h", samples)
        samples.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(params.nchannels)
        wav.setsampwidth(2)
        wav.setframerate(params.framerate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def rms(samples: array.array) -> float:
    """Root-mean-square amplitude."""
    return math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0


def add_white_noise(wav_bytes: bytes, snr_db: float, *, seed: int = 0) -> bytes:
    """Mix Gaussian white noise into a 16-bit WAV at the given signal-to-noise ratio.

    Lower ``snr_db`` means noisier audio (20 dB is mild, 5 dB is harsh). A fixed ``seed``
    keeps generated corpora reproducible.
    """
    samples, params = _read_pcm16(wav_bytes)
    signal_rms = rms(samples)
    if signal_rms == 0:
        return wav_bytes
    noise_rms = signal_rms / (10 ** (snr_db / 20))
    rng = random.Random(seed)
    mixed = array.array(
        "h", (max(-32768, min(32767, int(s + rng.gauss(0, noise_rms)))) for s in samples)
    )
    return _write_pcm16(mixed, params)


def concatenate_wavs(clips: list[bytes], *, gap_seconds: float = 0.6) -> bytes:
    """Join WAV clips with the same format, separated by short silences."""
    if not clips:
        raise ValueError("No clips to concatenate")
    first, params = _read_pcm16(clips[0])
    silence = array.array("h", [0] * int(params.framerate * params.nchannels * gap_seconds))
    joined = array.array("h", first)
    for clip in clips[1:]:
        samples, clip_params = _read_pcm16(clip)
        if (clip_params.framerate, clip_params.nchannels) != (params.framerate, params.nchannels):
            raise ValueError("All clips must share sample rate and channel count")
        joined.extend(silence)
        joined.extend(samples)
    return _write_pcm16(joined, params)
