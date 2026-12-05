"""WAV header helpers."""

from __future__ import annotations

import struct


def _find_chunk(data: bytes, chunk_id: bytes) -> int | None:
    """Offset of a RIFF sub-chunk header, or ``None``. Walks the chunk list from byte 12."""
    offset = 12
    while offset + 8 <= len(data):
        current = data[offset : offset + 4]
        if current == chunk_id:
            return offset
        if current == b"data":  # data runs to the end of a streamed file; stop here
            return None
        (size,) = struct.unpack_from("<I", data, offset + 4)
        offset += 8 + size + (size & 1)
    return None


def finalize_streamed_wav(data: bytes) -> bytes:
    """Rewrite the RIFF and ``data`` sizes of a WAV assembled from a stream.

    A streamed WAV is written before its length is known, so its header sizes are
    placeholders. Some players then refuse it or play only part of it. If the input is
    not a parseable WAV it is returned unchanged.
    """
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    data_offset = _find_chunk(data, b"data")
    if data_offset is None:
        return data
    payload_size = len(data) - (data_offset + 8)
    fixed = bytearray(data)
    struct.pack_into("<I", fixed, 4, len(data) - 8)
    struct.pack_into("<I", fixed, data_offset + 4, payload_size)
    return bytes(fixed)


def pcm_wav_duration_seconds(data: bytes) -> float | None:
    """Duration of a PCM WAV computed from its ``fmt `` chunk and actual payload size.

    More robust than the ``wave`` module for streamed files, whose ``data`` size field
    may be a placeholder.
    """
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    fmt_offset = _find_chunk(data, b"fmt ")
    data_offset = _find_chunk(data, b"data")
    if fmt_offset is None or data_offset is None:
        return None
    channels, sample_rate = struct.unpack_from("<HI", data, fmt_offset + 10)
    (bits,) = struct.unpack_from("<H", data, fmt_offset + 22)
    bytes_per_second = sample_rate * channels * max(bits, 8) // 8
    if not bytes_per_second:
        return None
    return round((len(data) - data_offset - 8) / bytes_per_second, 3)
