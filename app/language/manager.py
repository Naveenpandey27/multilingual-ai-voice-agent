"""Decides which language a user spoke and which language the assistant should answer in.

Signals, in order of precedence for the *reply* language:

1. An explicit request in the utterance ("reply in English", "Hindi mein bolo",
   "हिंदी में बताओ"). This also becomes the conversation's preference.
2. The conversation's stored preference (set by such a request or by the client).
3. The language of the utterance:
   a. STT provider metadata, when the provider reports a language. Sonex Valmiki does
      not report one today, but the hook is kept so it is used automatically if it does;
   b. otherwise the script/lexicon heuristic in :mod:`app.language.detector`.
4. For very short or unclassifiable utterances ("ok", "haan", "5"), the language of the
   previous user turn, so the assistant does not switch languages unnecessarily.

Hinglish is a language in its own right here: it is never forced into Hindi or English.
Valmiki sometimes writes spoken Hindustani in Urdu (Perso-Arabic) script. Since this
assistant speaks Hindi, English and Hinglish, such transcripts are treated as Hindi and
the reply is requested in Devanagari, which Pāṇini can speak.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from app.language.detector import Language, LanguageDetectionResult, detect_language

LanguageSource = Literal[
    "explicit_request", "preference", "provider", "detected", "conversation", "default"
]
Script = Literal["devanagari", "latin", "mixed", "perso_arabic", "other", "none"]

SUPPORTED: tuple[Language, ...] = (Language.HINDI, Language.ENGLISH, Language.HINGLISH)
SHORT_UTTERANCE_WORDS = 2
PERSO_ARABIC_LIMIT = 0.5
OTHER_SCRIPT_LIMIT = 0.5

# Codes an STT provider might report, mapped to our languages.
PROVIDER_CODES: dict[str, Language] = {
    "hi": Language.HINDI,
    "hi-in": Language.HINDI,
    "hin": Language.HINDI,
    "hindi": Language.HINDI,
    "en": Language.ENGLISH,
    "en-in": Language.ENGLISH,
    "en-us": Language.ENGLISH,
    "en-gb": Language.ENGLISH,
    "eng": Language.ENGLISH,
    "english": Language.ENGLISH,
    "hinglish": Language.HINGLISH,
    "hi-en": Language.HINGLISH,
    "en-hi": Language.HINGLISH,
    "hi_en": Language.HINGLISH,
    "mixed": Language.HINGLISH,
}

_LANGUAGE_WORDS: dict[str, Language] = {
    "english": Language.ENGLISH,
    "angrezi": Language.ENGLISH,
    "angreji": Language.ENGLISH,
    "hindi": Language.HINDI,
    "hinglish": Language.HINGLISH,
    "अंग्रेज़ी": Language.ENGLISH,
    "अंग्रेजी": Language.ENGLISH,
    "इंग्लिश": Language.ENGLISH,
    "हिंदी": Language.HINDI,
    "हिन्दी": Language.HINDI,
    "हिंग्लिश": Language.HINGLISH,
}
_LANG = r"(english|angrezi|angreji|hindi|hinglish)"
_LANG_DEV = r"(अंग्रेज़ी|अंग्रेजी|इंग्लिश|हिंदी|हिन्दी|हिंग्लिश)"
_EXPLICIT_PATTERNS = (
    # "reply in English", "can you please speak to me in Hindi", "explain it in Hinglish".
    # "in <language>" is required so "explain what Hindi means" or "how do you say
    # thank you in Hindi" (a translation question) do not change the reply language.
    re.compile(
        rf"\b(?:speak|reply|answer|respond|talk|continue|say\s+(?:it|that)|explain)\b"
        rf"(?:\s+\w+){{0,3}}?\s+in\s+{_LANG}\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\bswitch\s+(?:to\s+|over\s+to\s+)?{_LANG}\b", re.IGNORECASE),
    re.compile(rf"\bin\s+{_LANG}\s+(?:please|only|from now on)\b", re.IGNORECASE),
    # "Hindi mein bolo", "english me batao", "hinglish mein baat karo"
    re.compile(
        rf"\b{_LANG}\s+(?:me|mein|main|mai)\s+"
        r"(?:bolo|boliye|bolna|baat|batao|bataiye|bataye|jawab|samjhao|samjhaiye|likho)",
        re.IGNORECASE,
    ),
    # "हिंदी में बोलो", "अंग्रेज़ी में जवाब दो"
    re.compile(
        rf"{_LANG_DEV}\s*में\s*(?:बोलो|बोलिए|बोलिये|बात|बताओ|बताइए|बताइये|जवाब|समझाओ|समझाइए)"
    ),
)

LANGUAGE_NAMES = {
    Language.HINDI: "Hindi",
    Language.ENGLISH: "English",
    Language.HINGLISH: "Hinglish",
    Language.UNKNOWN: "the user's language",
}


@dataclass(frozen=True, slots=True)
class LanguageDecision:
    """Language of an utterance and the language/script the reply should use."""

    reply_language: Language
    source: LanguageSource
    utterance_language: Language
    confidence: float
    script: Script
    detection: LanguageDetectionResult | None = None
    provider_language: str | None = None
    # Set when the utterance asked for a language; the caller stores it as the preference.
    requested_language: Language | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "reply_language": self.reply_language.value,
            "utterance_language": self.utterance_language.value,
            "source": self.source,
            "confidence": self.confidence,
            "script": self.script,
            "provider_language": self.provider_language,
            "requested_language": self.requested_language.value if self.requested_language else None,
            "notes": list(self.notes),
        }


def script_of(detection: LanguageDetectionResult) -> Script:
    """Dominant writing system of the analysed text."""
    if detection.perso_arabic_ratio > PERSO_ARABIC_LIMIT:
        return "perso_arabic"
    if detection.other_script_ratio > OTHER_SCRIPT_LIMIT:
        return "other"
    if detection.language is Language.UNKNOWN and detection.devanagari_ratio == 0:
        return "none"
    if detection.devanagari_ratio >= 0.85:
        return "devanagari"
    if detection.devanagari_ratio > 0.15:
        return "mixed"
    return "latin"


class LanguageManager:
    """Resolves utterance and reply languages and writes the LLM's language instruction."""

    def __init__(self, default_language: Language = Language.ENGLISH) -> None:
        self.default_language = default_language

    # --- Parsing --------------------------------------------------------------------------
    @staticmethod
    def parse(code: str | None) -> Language | None:
        """Map a client- or provider-supplied code to a supported language (else ``None``)."""
        if not code:
            return None
        language = PROVIDER_CODES.get(code.strip().lower())
        return language if language in SUPPORTED else None

    @staticmethod
    def explicit_request(text: str) -> Language | None:
        """The language the user explicitly asked for in ``text``, if any."""
        for pattern in _EXPLICIT_PATTERNS:
            if match := pattern.search(text):
                return _LANGUAGE_WORDS.get(match.group(1).lower())
        return None

    # --- Decision -------------------------------------------------------------------------
    def decide(
        self,
        text: str,
        *,
        provider_language: str | None = None,
        preferred: Language | None = None,
        previous: Language | None = None,
    ) -> LanguageDecision:
        """Decide the reply language for ``text``.

        Args:
            text: The normalized transcript or typed message.
            provider_language: Language code reported by the STT provider, if any.
            preferred: The conversation's stored reply-language preference.
            previous: Language of the previous user turn in this conversation.
        """
        notes: list[str] = []
        detection = detect_language(text)
        script = script_of(detection)

        # What language is this utterance in?
        provider = self.parse(provider_language)
        if provider is not None:
            utterance, source, confidence = provider, "provider", 1.0
        elif script == "perso_arabic":
            utterance, source, confidence = Language.HINDI, "detected", 0.6
            notes.append(
                "Transcript is in Perso-Arabic (Urdu) script; treated as Hindustani and "
                "answered in Devanagari Hindi."
            )
        else:
            utterance, source, confidence = detection.language, "detected", detection.confidence
        if provider_language and provider is None:
            notes.append(f"Ignored unsupported provider language '{provider_language}'.")

        words = len(text.split())
        ambiguous = utterance is Language.UNKNOWN or script == "other" or words <= SHORT_UTTERANCE_WORDS
        reply, reply_source = utterance, source
        if ambiguous and previous is not None and previous in SUPPORTED:
            reply, reply_source = previous, "conversation"
            notes.append("Short or unclear utterance; kept the conversation's language.")
        elif reply not in SUPPORTED:
            reply, reply_source = self.default_language, "default"

        requested = self.explicit_request(text)
        if requested is not None:
            reply, reply_source = requested, "explicit_request"
        elif preferred is not None and preferred in SUPPORTED:
            reply, reply_source = preferred, "preference"

        return LanguageDecision(
            reply_language=reply,
            source=reply_source,
            utterance_language=utterance,
            confidence=round(confidence, 3),
            script=script,
            detection=detection,
            provider_language=provider_language,
            requested_language=requested,
            notes=tuple(notes),
        )

    # --- Prompting ------------------------------------------------------------------------
    def instruction(self, decision: LanguageDecision) -> str:
        """System-prompt paragraph telling the LLM which language and script to use."""
        language = decision.reply_language
        if language is Language.HINDI:
            target = (
                "Reply in natural, conversational Hindi written in Devanagari script. English "
                "words that Hindi speakers commonly use (for example 'meeting', 'phone', "
                "'online') may stay in English."
            )
        elif language is Language.ENGLISH:
            target = "Reply in clear, conversational English."
        else:
            if decision.script in ("mixed", "devanagari") and decision.utterance_language is not Language.ENGLISH:
                script = (
                    "Write the Hindi words in Devanagari and the English words in Latin "
                    "script, as the user's message does."
                )
            else:
                script = "Write it in Roman (Latin) script, the way the user does."
            target = (
                "Reply in Hinglish: the natural mix of Hindi and English the user is using. "
                f"Do not turn it into pure Hindi or pure English. {script}"
            )

        why = {
            "explicit_request": "The user asked for this language.",
            "preference": "This is the user's chosen reply language for this conversation.",
            "conversation": "Continue in the language of the conversation.",
        }.get(decision.source, "Match the language the user is speaking.")
        return (
            f"Language: {target} {why} Do not switch languages unless the user does or asks "
            "you to. Keep names, numbers, amounts, dates, product names and technical terms "
            "exactly as the user wrote them; do not translate them. Never use Urdu "
            "(Perso-Arabic) script."
        )
