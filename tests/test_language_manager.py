"""LanguageManager decisions and ResponseFormatter cleanup."""

from __future__ import annotations

import pytest

from app.conversation.formatter import ResponseFormatter
from app.language import Language, LanguageManager

L = LanguageManager()


@pytest.mark.parametrize(
    ("text", "language", "script"),
    [
        ("What time does the bank open tomorrow?", Language.ENGLISH, "latin"),
        ("बैंक कल कितने बजे खुलेगा?", Language.HINDI, "devanagari"),
        ("Yaar bank kal kitne baje khulega?", Language.HINGLISH, "latin"),
        ("कल bank कितने बजे open होगा?", Language.HINGLISH, "mixed"),
    ],
)
def test_distinguishes_hindi_english_and_mixed(text: str, language: Language, script: str) -> None:
    decision = L.decide(text)
    assert decision.utterance_language is language
    assert decision.reply_language is language  # Hinglish is not forced into Hindi/English
    assert decision.script == script
    assert decision.source == "detected"


def test_provider_language_is_used_when_available() -> None:
    decision = L.decide("Yaar bank kal kitne baje khulega?", provider_language="hi-IN")
    assert decision.utterance_language is Language.HINDI
    assert decision.source == "provider"


def test_unknown_provider_language_falls_back_to_detection() -> None:
    decision = L.decide("Hello there, how are you?", provider_language="xx")
    assert decision.source == "detected"
    assert decision.utterance_language is Language.ENGLISH
    assert any("Ignored unsupported provider language" in n for n in decision.notes)


def test_urdu_script_transcript_is_treated_as_hindi() -> None:
    # Valmiki returned this for spoken Hinglish in the Pāṇini round-trip test.
    decision = L.decide("یار، کل میٹنگ کتنے بجے ہے؟")
    assert decision.script == "perso_arabic"
    assert decision.reply_language is Language.HINDI
    assert "Never use Urdu" in L.instruction(decision)


def test_other_script_falls_back_to_conversation_or_default() -> None:
    assert L.decide("今天天气怎么样").reply_language is Language.ENGLISH
    assert L.decide("今天天气怎么样", previous=Language.HINDI).reply_language is Language.HINDI


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please reply in English", Language.ENGLISH),
        ("can you speak to me in Hindi", Language.HINDI),
        ("switch to Hinglish", Language.HINGLISH),
        ("Answer in Hindi only", Language.HINDI),
        ("hindi mein bolo", Language.HINDI),
        ("English me batao na", Language.ENGLISH),
        ("कृपया अंग्रेज़ी में जवाब दो", Language.ENGLISH),
        ("हिंदी में बताइए", Language.HINDI),
        # Not requests to change the reply language:
        ("Explain what Hindi means", None),
        ("How do you say thank you in Hindi?", None),
        ("I am learning English", None),
    ],
)
def test_explicit_language_requests(text: str, expected: Language | None) -> None:
    assert L.explicit_request(text) is expected


def test_preference_beats_detection_but_explicit_request_beats_preference() -> None:
    assert L.decide("How are you?", preferred=Language.HINDI).reply_language is Language.HINDI
    decision = L.decide("Reply in English please", preferred=Language.HINDI)
    assert decision.reply_language is Language.ENGLISH
    assert decision.requested_language is Language.ENGLISH


def test_instruction_preserves_names_numbers_and_terms() -> None:
    text = L.instruction(L.decide("Book 2 tickets to Goa on 5 March for Rahul"))
    assert "Keep names, numbers" in text and "technical terms" in text


def test_decide_does_not_modify_text() -> None:
    text = "Rahul ka PNR 4521367890 hai, API v2.1 use karo"
    decision = L.decide(text)
    assert decision.reply_language is Language.HINGLISH


# --- ResponseFormatter --------------------------------------------------------------------
F = ResponseFormatter(max_chars=120, max_sentences=3)


def test_formatter_joins_lists_into_sentences() -> None:
    out = F.format("Options:\n- Train\n- Bus\n1. Flight", target=Language.ENGLISH)
    assert out.text == "Options: Train. Bus. Flight."
    assert "joined_list" in out.changes


def test_formatter_hindi_list_uses_danda() -> None:
    out = F.format("- ट्रेन\n- बस", target=Language.HINDI)
    assert out.text == "ट्रेन। बस।"


def test_formatter_drops_sentence_cut_by_token_limit() -> None:
    out = F.format("First sentence. Second sentence. Third is cut", target=Language.ENGLISH, finish_reason="length")
    assert out.text == "First sentence. Second sentence."
    assert out.truncated


def test_formatter_limits_sentences_and_length() -> None:
    out = F.format("One. Two. Three. Four.", target=Language.ENGLISH)
    assert out.text == "One. Two. Three."
    long = F.format("word " * 60, target=Language.ENGLISH)
    assert len(long.text) <= 121 and long.text.endswith("…")


def test_formatter_flags_language_mismatch() -> None:
    assert not F.format("This is English.", target=Language.HINDI).language_consistent
    assert F.format("आपकी meeting कल है।", target=Language.HINDI).language_consistent
    urdu = F.format("آپ کی میٹنگ کل ہے۔", target=Language.HINDI)
    assert not urdu.language_consistent and urdu.script == "perso_arabic"


def test_formatter_keeps_devanagari_joiners() -> None:
    text = "क्‍ष"  # contains ZWJ (U+200D)
    assert F.format(text, target=Language.HINDI).text == text
