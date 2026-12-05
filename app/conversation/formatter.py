"""Turn raw LLM output into a short, speakable reply.

The system prompt already asks for plain spoken sentences, but models still emit
markdown, lists, emojis or URLs, and may be cut off by the token limit. The formatter
fixes those *without rewriting content*: words, names, numbers and technical terms are
kept exactly as generated. Every change is reported so it can be audited.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.language.detector import Language, detect_language
from app.language.manager import script_of
from app.language.normalizer import normalize_text

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
# Citation marks from search-backed answers: 【3†source】, [1], [1, 2]
_CITATION = re.compile(r"【[^】]{0,80}】|\[\d{1,2}(?:\s*[,–-]\s*\d{1,2})*\]")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_LIST_MARKER = re.compile(r"^\s*(?:[-*•+]|\d{1,2}[.)])\s+", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__|\*|`+|~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_TERMINAL = (".", "!", "?", "।", ":", ";", ",")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?।:;])")


def _is_emoji(ch: str) -> bool:
    """Emoji, pictographs and variation selectors. ZWJ/ZWNJ are kept (Devanagari uses them)."""
    code = ord(ch)
    return (
        0x1F000 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0xFE00 <= code <= 0xFE0F
        or unicodedata.category(ch) == "So"
    )


@dataclass(frozen=True, slots=True)
class FormattedResponse:
    """A reply ready for display and for speech synthesis."""

    text: str
    raw_text: str
    changes: tuple[str, ...]
    truncated: bool
    sentences: int
    reply_language: Language
    language_consistent: bool
    script: str

    def as_dict(self) -> dict[str, object]:
        return {
            "changes": list(self.changes),
            "truncated": self.truncated,
            "sentences": self.sentences,
            "reply_language": self.reply_language.value,
            "language_consistent": self.language_consistent,
            "script": self.script,
            "raw_chars": len(self.raw_text),
            "chars": len(self.text),
        }


# Pairs that count as "same language": a Hindi reply with a few English words is often
# detected as Hinglish and vice versa; both are fine for TTS and for the user.
_COMPATIBLE = {
    Language.HINDI: {Language.HINDI, Language.HINGLISH},
    Language.ENGLISH: {Language.ENGLISH},
    Language.HINGLISH: {Language.HINGLISH, Language.HINDI, Language.ENGLISH},
}


class ResponseFormatter:
    """Cleans LLM replies for voice output."""

    def __init__(self, *, max_chars: int = 600, max_sentences: int = 5) -> None:
        """
        Args:
            max_chars: Longest reply to speak; longer ones are cut at a sentence boundary.
            max_sentences: Most sentences to keep.
        """
        self.max_chars = max_chars
        self.max_sentences = max_sentences

    def format(
        self, raw: str, *, target: Language, finish_reason: str | None = None
    ) -> FormattedResponse:
        changes: list[str] = []
        text = unicodedata.normalize("NFC", raw)

        def apply(pattern: re.Pattern[str], repl: str, label: str) -> None:
            nonlocal text
            new = pattern.sub(repl, text)
            if new != text:
                changes.append(label)
                text = new

        apply(_CODE_BLOCK, " ", "removed_code")
        apply(_LINK, r"\1", "removed_link_targets")
        apply(_URL, "", "removed_urls")
        apply(_CITATION, "", "removed_citations")
        apply(_HEADING, "", "removed_markdown")
        if _LIST_MARKER.search(text):
            changes.append("joined_list")
            items = [_LIST_MARKER.sub("", line).strip() for line in text.splitlines()]
            text = " ".join(
                item if item.endswith(_TERMINAL) else f"{item}{'।' if target is Language.HINDI else '.'}"
                for item in items
                if item
            )
        apply(_EMPHASIS, "", "removed_markdown")
        without_emoji = "".join(ch for ch in text if not _is_emoji(ch))
        if without_emoji != text:
            changes.append("removed_emoji")
            text = without_emoji
        text = _SPACE_BEFORE_PUNCT.sub(lambda m: m.group(1), normalize_text(text))

        truncated = False
        sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
        if finish_reason == "length" and len(sentences) > 1 and not sentences[-1].endswith(_TERMINAL):
            # Cut off by the token limit: drop the half sentence rather than speak it.
            sentences.pop()
            truncated = True
            changes.append("dropped_incomplete_sentence")
        if len(sentences) > self.max_sentences:
            sentences = sentences[: self.max_sentences]
            truncated = True
            changes.append("limited_sentences")
        while len(sentences) > 1 and len(" ".join(sentences)) > self.max_chars:
            sentences.pop()
            truncated = True
            if "limited_length" not in changes:
                changes.append("limited_length")
        text = " ".join(sentences)
        if len(text) > self.max_chars:  # a single very long sentence
            text = text[: self.max_chars].rsplit(" ", 1)[0] + "…"
            truncated = True
            changes.append("limited_length")

        detection = detect_language(text)
        script = script_of(detection)
        reply_language = detection.language
        consistent = (
            script not in ("perso_arabic", "other")
            and (reply_language is Language.UNKNOWN or reply_language in _COMPATIBLE.get(target, {target}))
        )
        return FormattedResponse(
            text=text,
            raw_text=raw,
            changes=tuple(dict.fromkeys(changes)),
            truncated=truncated,
            sentences=len(sentences),
            reply_language=reply_language,
            language_consistent=consistent,
            script=script,
        )
