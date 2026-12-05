"""Text normalization for transcripts and for text sent to speech synthesis."""

from __future__ import annotations

import re
import unicodedata

# Zero-width space and BOM carry no meaning. ZWJ/ZWNJ (U+200D/U+200C) are deliberately
# kept: they change how Devanagari conjuncts render.
_INVISIBLE = dict.fromkeys(map(ord, "​﻿⁠"))
_WHITESPACE = re.compile(r"\s+")
_MARKDOWN = re.compile(r"(\*\*|__|\*|`+|^#{1,6}\s*|^\s*[-•]\s+)", re.MULTILINE)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def normalize_text(text: str) -> str:
    """Return NFC-normalized text with invisible characters removed and whitespace collapsed."""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    return _WHITESPACE.sub(" ", text).strip()


def clean_for_speech(text: str) -> str:
    """Strip markdown that an LLM may emit despite instructions, so TTS does not read it aloud."""
    text = _LINK.sub(r"\1", text)
    text = _MARKDOWN.sub("", text)
    return normalize_text(text)
