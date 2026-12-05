import pytest

from app.language import Language, clean_for_speech, detect_language, normalize_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("नमस्ते, आप कैसे हैं?", Language.HINDI),
        ("What is the weather like in Delhi today?", Language.ENGLISH),
        ("Yaar mujhe kal ki meeting ke baare mein batao", Language.HINGLISH),
        ("Aap kaise ho? Sab theek hai na?", Language.HINGLISH),
        ("मुझे एक coffee order करनी है please", Language.HINGLISH),
        ("", Language.UNKNOWN),
        ("12345 !!!", Language.UNKNOWN),
    ],
)
def test_detect_language(text: str, expected: Language) -> None:
    assert detect_language(text).language is expected


def test_english_with_ambiguous_words_stays_english() -> None:
    # "main", "do", "the", "to" are also Hindi words but are excluded from the lexicon.
    assert detect_language("Do the main thing to fix it").language is Language.ENGLISH


def test_normalize_text_collapses_whitespace_and_invisible_chars() -> None:
    assert normalize_text("  hello​ \n world﻿ ") == "hello world"


def test_normalize_text_keeps_devanagari_joiners() -> None:
    text = "क्‍ष"
    assert normalize_text(text) == text


def test_clean_for_speech_strips_markdown() -> None:
    raw = "## Title\n- **Bold** point with `code` and [a link](https://x.y)"
    assert clean_for_speech(raw) == "Title Bold point with code and a link"
