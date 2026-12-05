"""Lightweight Hindi / English / Hinglish detection.

Sonex Valmiki detects the spoken language internally but does not return it, so the
pipeline classifies the transcript itself to steer the reply language. The heuristic is:

1. Mostly Devanagari letters -> Hindi.
2. A real mix of Devanagari and Latin letters -> Hinglish (code-mixed).
3. Latin script with enough romanized-Hindi function words -> Hinglish.
4. Otherwise Latin script -> English.

This is deliberately dependency-free and explainable. It can be swapped for a model-based
detector later behind the same ``detect_language`` signature.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum


class Language(StrEnum):
    """Languages the agent distinguishes."""

    HINDI = "hi"
    ENGLISH = "en"
    HINGLISH = "hinglish"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class LanguageDetectionResult:
    """Detected language plus the signals used to decide it."""

    language: Language
    confidence: float
    devanagari_ratio: float
    romanized_hindi_ratio: float
    # Share of letters in scripts other than Devanagari and Latin (e.g. Tamil, Chinese,
    # Perso-Arabic).
    other_script_ratio: float = 0.0
    # Share of letters in Perso-Arabic script. Valmiki sometimes writes spoken
    # Hindustani/Hinglish in Urdu script, so this is tracked separately.
    perso_arabic_ratio: float = 0.0


# High-frequency romanized Hindi words. Words that are also common English words
# ("the", "is", "me", "to", "main", "do", "par", "hi") are excluded to avoid false positives.
ROMANIZED_HINDI_WORDS: frozenset[str] = frozenset(
    """
    hai hain hoon hun ho tha thi nahi nahin na kya kyu kyun kyon kyunki kaise kaisa
    kaisi kab kahan kaha kaun kitna kitne kitni aap aapka aapki aapke tum tumhara tumhari
    mera meri mere mujhe mujhko hum humko hamara hamari tera teri tujhe uska uski unka unki
    yeh ye woh wo voh aur lekin magar bhi toh sirf bas abhi kal aaj kuch bahut zyada thoda
    accha acha achha theek thik sahi haan ji yaar bhai matlab chahiye sakta sakti sakte
    karna karo karte karta karti kar raha rahi rahe gaya gayi gaye hota hoti hote liye
    wala wali wale sab apna apni apne kaam ghar din raat paisa paise samajh pata dekho
    bolo batao bataiye chalo chal jaana jao aana aao khana pani mat agar phir fir
    """.split()
)

_TOKEN = re.compile(r"[a-zA-Z]+")
_DEVANAGARI_START, _DEVANAGARI_END = 0x0900, 0x097F
HINDI_THRESHOLD = 0.85
MIXED_THRESHOLD = 0.15
HINGLISH_WORD_RATIO = 0.2
HINGLISH_MIN_WORDS = 2


_PERSO_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _is_devanagari(ch: str) -> bool:
    return _DEVANAGARI_START <= ord(ch) <= _DEVANAGARI_END


def _is_perso_arabic(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _PERSO_ARABIC_RANGES)


def detect_language(text: str) -> LanguageDetectionResult:
    """Classify ``text`` as Hindi, English or Hinglish."""
    devanagari = latin = other = arabic = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if _is_devanagari(ch):
            devanagari += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            latin += 1
        else:
            other += 1
            arabic += _is_perso_arabic(ch)
    letters = devanagari + latin
    other_ratio = round(other / (letters + other), 3) if other else 0.0
    arabic_ratio = round(arabic / (letters + other), 3) if arabic else 0.0
    if letters == 0:
        return LanguageDetectionResult(Language.UNKNOWN, 0.0, 0.0, 0.0, other_ratio, arabic_ratio)

    dev_ratio = devanagari / letters
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    hits = sum(1 for t in tokens if t in ROMANIZED_HINDI_WORDS)
    roman_ratio = hits / len(tokens) if tokens else 0.0

    if dev_ratio >= HINDI_THRESHOLD:
        language, confidence = Language.HINDI, dev_ratio
    elif dev_ratio > MIXED_THRESHOLD:
        language, confidence = Language.HINGLISH, 1.0 - abs(0.5 - dev_ratio)
    elif hits >= HINGLISH_MIN_WORDS and roman_ratio >= HINGLISH_WORD_RATIO:
        language, confidence = Language.HINGLISH, min(1.0, 0.5 + roman_ratio)
    else:
        language, confidence = Language.ENGLISH, 1.0 - roman_ratio

    return LanguageDetectionResult(
        language=language,
        confidence=round(confidence, 3),
        devanagari_ratio=round(dev_ratio, 3),
        romanized_hindi_ratio=round(roman_ratio, 3),
        other_script_ratio=other_ratio,
        perso_arabic_ratio=arabic_ratio,
    )
