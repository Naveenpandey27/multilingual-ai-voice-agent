"""Voice configuration and language-aware voice selection.

Pāṇini voices are speakers, not languages: any voice can read any supported language,
but with its own native accent (Sonex docs). So this module:

* chooses a voice per *text* language from ``config/voices.json``,
* validates explicitly requested voices against the live catalogue (Pāṇini would
  otherwise silently fall back to its default voice), and
* explains when a chosen voice will read the text with a non-native accent.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.core.errors import ProviderError, UnknownVoiceError
from app.language.detector import Language
from app.services.tts.base import TextToSpeechService, VoiceInfo

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    Language.HINDI: "Hindi",
    Language.ENGLISH: "English",
    Language.HINGLISH: "Hinglish",
    Language.UNKNOWN: "Unknown",
}


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    """Which languages to speak and which voice to use for each."""

    supported_languages: tuple[Language, ...]
    default_voices: dict[Language, str] = field(default_factory=dict)
    native_voice_languages: dict[Language, tuple[str, ...]] = field(default_factory=dict)
    fallback_voice: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> VoiceConfig:
        """Build from the JSON structure documented in ``config/voices.json``."""
        try:
            return cls(
                supported_languages=tuple(Language(c) for c in data["supported_languages"]),
                default_voices={Language(k): v for k, v in data.get("default_voices", {}).items() if v},
                native_voice_languages={
                    Language(k): tuple(v) for k, v in data.get("native_voice_languages", {}).items()
                },
                fallback_voice=data.get("fallback_voice") or None,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid voice configuration: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path, *, override_voice: str | None = None) -> VoiceConfig:
        """Load ``path``. ``override_voice`` (``SONEX_TTS_VOICE_ID``) forces one voice for all languages."""
        config = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        if override_voice:
            config = cls(
                supported_languages=config.supported_languages,
                default_voices=dict.fromkeys(config.supported_languages, override_voice),
                native_voice_languages=config.native_voice_languages,
                fallback_voice=override_voice,
            )
        return config


class VoiceCatalog:
    """Caches the provider's voice list (``GET /v1/voices`` is free but not instant)."""

    def __init__(self, tts: TextToSpeechService, *, ttl_seconds: float = 300.0) -> None:
        self._tts = tts
        self._ttl = ttl_seconds
        self._voices: list[VoiceInfo] | None = None
        self._fetched_at = 0.0

    async def voices(self, *, refresh: bool = False) -> list[VoiceInfo]:
        """All voices. Raises :class:`ProviderError` if the catalogue cannot be fetched."""
        if refresh or self._voices is None or time.monotonic() - self._fetched_at > self._ttl:
            self._voices = await self._tts.list_voices()
            self._fetched_at = time.monotonic()
        return self._voices

    async def voices_or_none(self) -> list[VoiceInfo] | None:
        """Like :meth:`voices`, but ``None`` (logged) instead of raising."""
        try:
            return await self.voices()
        except ProviderError as exc:
            logger.warning("Voice catalogue unavailable; skipping voice validation: %s", exc.message)
            return self._voices  # stale data is better than none


VoiceSource = Literal["requested", "language_default", "fallback", "provider_default"]


@dataclass(frozen=True, slots=True)
class VoiceChoice:
    """The voice picked for one synthesis and why."""

    voice_id: str | None  # None = let Pāṇini use its platform default
    source: VoiceSource
    voice: VoiceInfo | None = None
    accent_note: str | None = None


class VoiceSelector:
    """Pick a voice for a text language, honouring an explicit request when valid."""

    def __init__(self, config: VoiceConfig, catalog: VoiceCatalog) -> None:
        self.config = config
        self.catalog = catalog

    def is_native(self, voice: VoiceInfo, language: Language) -> bool | None:
        """Whether ``voice`` is a native speaker for ``language`` (``None`` if unknown)."""
        natives = self.config.native_voice_languages.get(language)
        if not natives or not voice.language:
            return None
        return voice.language in natives

    def _accent_note(self, voice: VoiceInfo | None, language: Language) -> str | None:
        if voice is None or self.is_native(voice, language) is not False:
            return None
        return (
            f"{voice.name} is a native {voice.language} speaker, so this "
            f"{LANGUAGE_NAMES[language]} text will be read with a {voice.language} accent."
        )

    async def choose(self, language: Language, requested_voice: str | None = None) -> VoiceChoice:
        """Select a voice.

        Raises:
            UnknownVoiceError: ``requested_voice`` is not in the account's catalogue.
        """
        catalog = await self.catalog.voices_or_none()
        by_id = {v.id: v for v in catalog} if catalog is not None else None

        if requested_voice:
            if by_id is not None and requested_voice not in by_id:
                raise UnknownVoiceError(
                    f"Voice '{requested_voice}' does not exist. See GET /api/v1/tts/voices."
                )
            voice = by_id.get(requested_voice) if by_id else None
            return VoiceChoice(requested_voice, "requested", voice, self._accent_note(voice, language))

        candidates: list[tuple[str | None, VoiceSource]] = [
            (self.config.default_voices.get(language), "language_default"),
            (self.config.fallback_voice, "fallback"),
        ]
        for voice_id, source in candidates:
            if not voice_id:
                continue
            if by_id is not None and voice_id not in by_id:
                logger.warning("Configured voice %s is not in the catalogue; skipping it", voice_id)
                continue
            voice = by_id.get(voice_id) if by_id else None
            return VoiceChoice(voice_id, source, voice, self._accent_note(voice, language))
        return VoiceChoice(None, "provider_default")

    async def recommended(self, language: Language) -> list[VoiceInfo]:
        """Catalogue voices that are native speakers for ``language``."""
        voices = await self.catalog.voices()
        return [v for v in voices if self.is_native(v, language)]
