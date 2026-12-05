"""Text normalization for WER/CER, with explicit, documented levels.

Scores are always reported per level so the effect of each normalization decision is
visible instead of hidden inside one number:

``raw``
    Unicode NFC, zero-width characters (except ZWJ/ZWNJ) removed, whitespace collapsed.
    Everything else counts: case, punctuation, script.
``standard`` (the headline metric)
    ``raw`` + case folding of Latin text + punctuation removed (including the Devanagari
    danda ``।``/``॥``). Hyphens/apostrophes inside words are removed too ("Wi-Fi" →
    "wifi", "router's" → "routers"), and thousands separators inside numbers
    ("2,500" → "2500"). Punctuation is a formatting choice of the STT model, not a
    recognition error, so it should not count against it.
``lenient``
    ``standard`` + Devanagari spelling variants that are pronounced the same or almost
    the same are unified: nukta removed (ज़ → ज, फ़ → फ), chandrabindu → anusvara
    (माँ → मां), Devanagari digits → ASCII digits (४५ → 45). These differences are common
    between equally correct Hindi transcriptions. Reported separately because they also
    hide some genuine errors.

What is deliberately **not** normalized:

* Script. Devanagari and Roman (Latin) Hindi are never transliterated into each other.
  A Roman reference is never compared with a Devanagari transcript: Hinglish samples
  carry a second, native-script reference and the matching one is chosen by the
  transcript's dominant script (see :func:`app.evaluation.scoring.score_transcript`).
* Numbers vs number words ("seven" vs "7", "सात" vs "7"). Converting between them for
  Hindi is unreliable; these are reported as a separate error category instead.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

NormalizationLevel = Literal["raw", "standard", "lenient"]
LEVELS: tuple[NormalizationLevel, ...] = ("raw", "standard", "lenient")

_ZERO_WIDTH = dict.fromkeys(map(ord, "​﻿⁠"))  # ZWJ/ZWNJ kept on purpose
_WHITESPACE = re.compile(r"\s+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_INWORD_JOINERS = re.compile(r"(?<=\w)['’\-](?=\w)")
_NUKTA = "़"
_CHANDRABINDU, _ANUSVARA = "ँ", "ं"
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _raw(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    return _WHITESPACE.sub(" ", text).strip()


def _standard(text: str) -> str:
    text = _THOUSANDS.sub("", _raw(text))
    text = _INWORD_JOINERS.sub("", text)
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return _WHITESPACE.sub(" ", text).strip().casefold()


def _lenient(text: str) -> str:
    text = unicodedata.normalize("NFD", _standard(text)).replace(_NUKTA, "")
    text = unicodedata.normalize("NFC", text).replace(_CHANDRABINDU, _ANUSVARA)
    return text.translate(_DEVANAGARI_DIGITS)


_FUNCTIONS = {"raw": _raw, "standard": _standard, "lenient": _lenient}


def normalize(text: str, level: NormalizationLevel = "standard") -> str:
    """Normalize ``text`` for scoring at ``level``."""
    return _FUNCTIONS[level](text)


Script = Literal["latin", "devanagari", "mixed", "perso_arabic", "other", "none"]


def dominant_script(text: str) -> Script:
    """Writing system of the letters in ``text``.

    ``mixed`` means both Devanagari and Latin letters with neither above 85%, which is
    how Valmiki writes code-switched speech (Hindi in Devanagari, English in Latin).
    """
    counts = {"latin": 0, "devanagari": 0, "perso_arabic": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F or 0xFB50 <= code <= 0xFEFF:
            counts["perso_arabic"] += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            counts["latin"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    if total == 0:
        return "none"
    for script in ("perso_arabic", "other"):
        if counts[script] / total > 0.5:
            return script  # type: ignore[return-value]
    devanagari = counts["devanagari"] / total
    if devanagari >= 0.85:
        return "devanagari"
    if devanagari <= 0.15:
        return "latin"
    return "mixed"
