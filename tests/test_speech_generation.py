"""SpeechGenerator, voice selection, temporary audio storage and metadata records."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.core.errors import (
    AudioNotFoundError,
    EmptyTextError,
    ProviderUnavailableError,
    UnknownVoiceError,
    UnsupportedLanguageError,
)
from app.language import Language
from app.services.tts.base import SynthesisOptions
from app.speech import AudioFileStore, SpeechGenerator, VoiceCatalog, VoiceConfig, VoiceSelector
from tests.conftest import TEST_VOICE_CONFIG, FakeTTS, make_speech

ROOT = Path(__file__).resolve().parent.parent


# --- Language and voice per text ----------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "language", "voice"),
    [
        ("नमस्ते, आज मौसम बहुत अच्छा है।", Language.HINDI, "v_hi"),
        ("The weather is lovely today.", Language.ENGLISH, "v_en"),
        ("Yaar, aaj ka weather kaisa hai?", Language.HINGLISH, "v_hg"),
        ("मुझे next week की flight book करनी है", Language.HINGLISH, "v_hg"),
    ],
)
async def test_detects_language_and_uses_its_default_voice(
    speech: SpeechGenerator, fake_tts: FakeTTS, text: str, language: Language, voice: str
) -> None:
    generated = await speech.generate(text)
    assert generated.language is language
    assert generated.language_source == "detected"
    assert generated.voice.voice_id == voice
    assert generated.voice.source == "language_default"
    assert generated.voice.accent_note is None
    assert fake_tts.calls == [(text, voice)]


async def test_explicit_language_overrides_detection(speech: SpeechGenerator) -> None:
    generated = await speech.generate("Namaste", language="hi")
    assert generated.language is Language.HINDI
    assert generated.language_source == "requested"
    assert generated.voice.voice_id == "v_hi"


async def test_requested_voice_is_validated(speech: SpeechGenerator, fake_tts: FakeTTS) -> None:
    with pytest.raises(UnknownVoiceError):
        await speech.generate("Hello", voice_id="does-not-exist")
    assert fake_tts.calls == []  # Panini would silently fall back; we fail clearly instead


async def test_non_native_voice_gets_accent_note(speech: SpeechGenerator) -> None:
    generated = await speech.generate("नमस्ते, आप कैसे हैं?", voice_id="v_us")
    assert generated.voice.source == "requested"
    assert "English accent" in generated.voice.accent_note
    assert "Mark" in generated.voice.accent_note


async def test_hindi_voice_is_native_for_hinglish(speech: SpeechGenerator) -> None:
    generated = await speech.generate("Yaar kal meeting kitne baje hai", voice_id="v_hi")
    assert generated.voice.accent_note is None


async def test_missing_catalogue_voice_falls_back(tmp_path: Path) -> None:
    config = VoiceConfig(
        supported_languages=TEST_VOICE_CONFIG.supported_languages,
        default_voices={Language.HINDI: "retired_voice"},
        native_voice_languages=TEST_VOICE_CONFIG.native_voice_languages,
        fallback_voice="v_en",
    )
    tts = FakeTTS()
    generated = await make_speech(tts, tmp_path, config).generate("नमस्ते")
    assert generated.voice.voice_id == "v_en"
    assert generated.voice.source == "fallback"


async def test_catalogue_outage_skips_validation(tmp_path: Path) -> None:
    class NoCatalogue(FakeTTS):
        async def list_voices(self):
            raise ProviderUnavailableError("down", provider="x")

    tts = NoCatalogue()
    generated = await make_speech(tts, tmp_path).generate("Hello", voice_id="any-voice")
    assert generated.voice.voice_id == "any-voice"
    assert tts.calls == [("Hello", "any-voice")]


async def test_catalogue_is_cached(tmp_path: Path) -> None:
    class Counting(FakeTTS):
        lists = 0

        async def list_voices(self):
            Counting.lists += 1
            return await super().list_voices()

    speech = make_speech(Counting(), tmp_path)
    await speech.generate("Hello")
    await speech.generate("नमस्ते")
    assert Counting.lists == 1


# --- Input handling -----------------------------------------------------------------------
@pytest.mark.parametrize("text", ["", "   ", "** **", "\n\n"])
async def test_empty_input_rejected(speech: SpeechGenerator, fake_tts: FakeTTS, text: str) -> None:
    with pytest.raises(EmptyTextError):
        await speech.generate(text)
    assert fake_tts.calls == []


@pytest.mark.parametrize(
    "text",
    [
        "வணக்கம், இன்று வானிலை எப்படி உள்ளது?",  # Tamil
        "今天天气怎么样？",  # Chinese
        "Привет, как дела?",  # Russian
    ],
)
async def test_unsupported_language_text_rejected(
    speech: SpeechGenerator, fake_tts: FakeTTS, text: str
) -> None:
    with pytest.raises(UnsupportedLanguageError, match="hi \\(Hindi\\)"):
        await speech.generate(text)
    assert fake_tts.calls == []


@pytest.mark.parametrize("code", ["ta", "fr", "unknown", "xx-YY"])
async def test_unsupported_language_code_rejected(speech: SpeechGenerator, code: str) -> None:
    with pytest.raises(UnsupportedLanguageError):
        await speech.generate("Hello", language=code)


async def test_numbers_and_punctuation_pass_through_but_markdown_is_removed(
    speech: SpeechGenerator, fake_tts: FakeTTS
) -> None:
    await speech.generate("**Total:** ₹1,299.50 on 12/05 at 10:30 AM — call 98765-43210!")
    assert fake_tts.calls[0][0] == "Total: ₹1,299.50 on 12/05 at 10:30 AM — call 98765-43210!"


async def test_numbers_only_text_is_allowed(speech: SpeechGenerator) -> None:
    generated = await speech.generate("12345")
    assert generated.language is Language.UNKNOWN
    assert generated.voice.source == "fallback"


async def test_options_are_forwarded(speech: SpeechGenerator, fake_tts: FakeTTS) -> None:
    options = SynthesisOptions(output_format="wav", sample_rate=16000, speed=0.8)
    await speech.generate("Hello", options=options)
    assert fake_tts.options == [options]


# --- Storage and metadata -----------------------------------------------------------------
async def test_audio_stored_and_metadata_recorded(speech: SpeechGenerator) -> None:
    generated = await speech.generate("नमस्ते दुनिया")
    stored = generated.stored
    assert stored is not None and stored.path.read_bytes() == b"ID3fake-mp3"
    assert stored.path.suffix == ".mp3"

    records = await speech.log.read()
    assert len(records) == 1
    record = records[0]
    assert record.record_id == generated.record_id
    assert record.status == "ok"
    assert record.language.code == "hi"
    assert record.voice.id == "v_hi" and record.voice.name == "Priya"
    assert record.audio.audio_id == stored.audio_id
    assert record.latency.api_ms == 120.0
    assert record.text.chars == len("नमस्ते दुनिया")
    assert record.text.text is None  # text is not stored by default
    assert "नमस्ते" not in speech.log.path.read_text(encoding="utf-8")


async def test_persist_false_writes_no_file(speech: SpeechGenerator) -> None:
    generated = await speech.generate("Hello", persist=False)
    assert generated.stored is None
    assert list(speech.store.directory.iterdir()) == []


async def test_provider_failure_is_recorded_then_raised(tmp_path: Path) -> None:
    speech = make_speech(FakeTTS(fail=True), tmp_path)
    with pytest.raises(ProviderUnavailableError):
        await speech.generate("Hello")
    (record,) = await speech.log.read()
    assert record.status == "error"
    assert record.error.code == "provider_unavailable"
    assert record.audio is None


async def test_store_expires_and_cleans_up(tmp_path: Path) -> None:
    store = AudioFileStore(tmp_path / "a", ttl_seconds=60, max_files=10)
    stored = await store.save(b"data", output_format="wav", content_type="audio/wav")
    assert (await store.get(stored.audio_id)).path.exists()
    if os.name == "posix":
        assert stored.path.stat().st_mode & 0o077 == 0  # owner-only

    # Force expiry.
    store._index[stored.audio_id] = stored.__class__(
        **{**{f: getattr(stored, f) for f in stored.__slots__}, "expires_at": datetime.now(UTC) - timedelta(seconds=1)}
    )
    assert await store.cleanup_expired() == 1
    assert not stored.path.exists()
    with pytest.raises(AudioNotFoundError):
        await store.get(stored.audio_id)


async def test_store_caps_file_count(tmp_path: Path) -> None:
    store = AudioFileStore(tmp_path / "a", ttl_seconds=60, max_files=2)
    first = await store.save(b"1", output_format="mp3", content_type="audio/mpeg")
    await store.save(b"2", output_format="mp3", content_type="audio/mpeg")
    await store.save(b"3", output_format="mp3", content_type="audio/mpeg")
    assert not first.path.exists()
    assert len(list(store.directory.iterdir())) == 2


@pytest.mark.parametrize("bad_id", ["../../etc/passwd", "abc", "0" * 31 + "/", "A" * 32])
async def test_store_rejects_malformed_ids(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(AudioNotFoundError):
        await AudioFileStore(tmp_path / "a").get(bad_id)


async def test_store_clear_removes_only_its_own_files(tmp_path: Path) -> None:
    store = AudioFileStore(tmp_path / "a")
    await store.save(b"x", output_format="wav", content_type="audio/wav")
    leftover = store.directory / ("f" * 32 + ".mp3")  # from a previous run
    leftover.write_bytes(b"old")
    unrelated = store.directory / "keep-me.txt"
    unrelated.write_text("not ours")
    await store.clear()
    assert [p.name for p in store.directory.iterdir()] == ["keep-me.txt"]


# --- Config -------------------------------------------------------------------------------
def test_project_voice_config_is_valid() -> None:
    config = VoiceConfig.load(ROOT / "config" / "voices.json")
    assert set(config.supported_languages) == {Language.HINDI, Language.ENGLISH, Language.HINGLISH}
    assert set(config.default_voices) == set(config.supported_languages)


def test_override_voice_applies_to_every_language() -> None:
    config = VoiceConfig.load(ROOT / "config" / "voices.json", override_voice="forced")
    assert set(config.default_voices.values()) == {"forced"}


def test_invalid_voice_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid voice configuration"):
        VoiceConfig.from_dict({"supported_languages": ["klingon"]})


async def test_recommended_voices_by_language(fake_tts: FakeTTS) -> None:
    selector = VoiceSelector(TEST_VOICE_CONFIG, VoiceCatalog(fake_tts))
    assert [v.id for v in await selector.recommended(Language.ENGLISH)] == ["v_en", "v_us"]
    assert {v.id for v in await selector.recommended(Language.HINGLISH)} == {"v_hi", "v_hg"}
    json.dumps([v.id for v in await selector.recommended(Language.HINDI)])
