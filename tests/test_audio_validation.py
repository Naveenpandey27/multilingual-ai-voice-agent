import pytest

from app.audio.validation import AudioFormat, sniff_format, validate_audio
from app.core.errors import AudioTooLargeError, AudioValidationError, UnsupportedAudioFormatError
from tests.conftest import make_wav

LIMITS = {"max_bytes": 10 * 1024 * 1024, "max_seconds": 600.0}
PADDING = b"\x00" * 256


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"ID3\x04\x00", AudioFormat.MP3),
        (b"\xff\xfb\x90\x00", AudioFormat.MP3),
        (b"\xff\xf1\x50\x80", AudioFormat.AAC),
        (b"fLaC\x00\x00", AudioFormat.FLAC),
        (b"OggS\x00\x02", AudioFormat.OGG),
        (b"\x1a\x45\xdf\xa3\x01", AudioFormat.WEBM),
        (b"\x00\x00\x00\x20ftypM4A ", AudioFormat.M4A),
        (b"%PDF-1.7", None),
    ],
)
def test_sniff_format(header: bytes, expected: AudioFormat | None) -> None:
    assert sniff_format(header + PADDING) is expected


def test_valid_wav_reports_duration_and_safe_filename() -> None:
    audio = validate_audio(make_wav(seconds=1.0), filename="../../etc/My Clip!.mp3", **LIMITS)
    assert audio.format is AudioFormat.WAV
    assert audio.content_type == "audio/wav"
    assert audio.duration_seconds == pytest.approx(1.0)
    assert audio.filename == "MyClip.wav"  # path stripped, extension matches real format


def test_empty_audio_rejected() -> None:
    with pytest.raises(AudioValidationError, match="empty"):
        validate_audio(b"", **LIMITS)


def test_oversized_audio_rejected() -> None:
    with pytest.raises(AudioTooLargeError):
        validate_audio(make_wav(seconds=1.0), max_bytes=1000, max_seconds=600)


def test_overlong_wav_rejected() -> None:
    with pytest.raises(AudioTooLargeError, match="second"):
        validate_audio(make_wav(seconds=2.0), max_bytes=LIMITS["max_bytes"], max_seconds=1.0)


def test_unknown_format_rejected() -> None:
    with pytest.raises(UnsupportedAudioFormatError):
        validate_audio(b"not audio at all" + PADDING, **LIMITS)
