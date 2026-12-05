"""Turn assistant text into speech: validate, pick language and voice, synthesize,
store temporarily and record metadata."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

from app.core.errors import EmptyTextError, ProviderError, UnsupportedLanguageError
from app.core.jsonl import JsonlLog
from app.language.detector import Language, detect_language
from app.language.normalizer import clean_for_speech
from app.services.tts.base import (
    SpeechStream,
    SynthesisOptions,
    SynthesisResult,
    TextToSpeechService,
)
from app.speech.records import (
    AudioMeta,
    ErrorMeta,
    LanguageMeta,
    LatencyMeta,
    ProviderMeta,
    TextMeta,
    TtsGenerationRecord,
    VoiceMeta,
)
from app.speech.storage import AudioFileStore, StoredAudio
from app.speech.voices import LANGUAGE_NAMES, VoiceChoice, VoiceSelector

logger = logging.getLogger(__name__)

OTHER_SCRIPT_LIMIT = 0.5


@dataclass(frozen=True, slots=True)
class GeneratedSpeech:
    """Result of :meth:`SpeechGenerator.generate`."""

    result: SynthesisResult
    spoken_text: str
    language: Language
    language_source: str
    voice: VoiceChoice
    stored: StoredAudio | None
    record_id: str | None


class SpeechGenerator:
    """Business layer over a :class:`TextToSpeechService`."""

    def __init__(
        self,
        tts: TextToSpeechService,
        voices: VoiceSelector,
        *,
        store: AudioFileStore | None = None,
        log: JsonlLog[TtsGenerationRecord] | None = None,
        log_text: bool = False,
    ) -> None:
        self.tts = tts
        self.voices = voices
        self.store = store
        self.log = log
        self._log_text = log_text

    @property
    def supported_languages(self) -> tuple[Language, ...]:
        return self.voices.config.supported_languages

    # --- Input preparation ----------------------------------------------------------------
    @staticmethod
    def prepare_text(text: str) -> str:
        """Strip markdown and normalize whitespace. Numbers and punctuation are kept as-is
        for Pāṇini to read (its handling of them is not documented, so we do not rewrite)."""
        spoken = clean_for_speech(text)
        if not spoken:
            raise EmptyTextError("There is no text to synthesize.")
        return spoken

    def resolve_language(self, text: str, requested: str | None) -> tuple[Language, str]:
        """Return ``(language, source)`` for ``text``.

        Raises:
            UnsupportedLanguageError: ``requested`` is not a supported code, or the text is
                mostly in a script this assistant does not speak.
        """
        supported = ", ".join(f"{c.value} ({LANGUAGE_NAMES[c]})" for c in self.supported_languages)
        if requested and requested != "auto":
            try:
                language = Language(requested)
            except ValueError:
                language = None
            if language is None or language not in self.supported_languages:
                raise UnsupportedLanguageError(
                    f"Language '{requested}' is not supported. Supported: {supported}, or 'auto'."
                )
            return language, "requested"

        detection = detect_language(text)
        if detection.other_script_ratio > OTHER_SCRIPT_LIMIT:
            raise UnsupportedLanguageError(
                f"The text appears to be in a language this assistant does not speak. "
                f"Supported: {supported}."
            )
        # UNKNOWN here means no letters at all (numbers/punctuation): allowed.
        return detection.language, "detected"

    # --- Generation -----------------------------------------------------------------------
    async def generate(
        self,
        text: str,
        *,
        language: str | None = None,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
        context: str = "api",
        persist: bool = True,
    ) -> GeneratedSpeech:
        """Synthesize ``text`` and return audio plus metadata.

        Args:
            text: Text to speak, typically the LLM reply.
            language: ``hi``, ``en``, ``hinglish`` or ``auto``/``None`` to detect.
            voice_id: Explicit voice; otherwise chosen per language from config.
            options: Format, sample rate and speed overrides.
            context: Stored on the metadata record (e.g. ``api``, ``voice_turn``).
            persist: Save the audio to temporary storage so it can be fetched by ID.

        Raises:
            EmptyTextError, UnsupportedLanguageError, UnknownVoiceError, TextTooLongError,
            ValueError (invalid options), ProviderError.
        """
        spoken = self.prepare_text(text)
        lang, lang_source = self.resolve_language(spoken, language)
        choice = await self.voices.choose(lang, voice_id)

        try:
            result = await self.tts.synthesize(spoken, voice_id=choice.voice_id, options=options)
        except ProviderError as exc:
            await self._record(spoken, lang, lang_source, choice, context, error=exc)
            raise

        stored = None
        if persist and self.store is not None:
            stored = await self.store.save(
                result.audio, output_format=result.output_format, content_type=result.content_type
            )
        record_id = await self._record(
            spoken, lang, lang_source, choice, context, result=result, stored=stored
        )
        logger.info(
            "Generated speech: lang=%s voice=%s (%s) %d chars in %.0f ms",
            lang.value,
            choice.voice_id or "default",
            choice.source,
            len(spoken),
            result.latency_ms or 0,
        )
        return GeneratedSpeech(result, spoken, lang, lang_source, choice, stored, record_id)

    async def open_stream(
        self,
        text: str,
        *,
        language: str | None = None,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
    ) -> tuple[SpeechStream, Language, VoiceChoice]:
        """Validate, choose a voice and open a provider stream (caller closes it)."""
        spoken = self.prepare_text(text)
        lang, _ = self.resolve_language(spoken, language)
        choice = await self.voices.choose(lang, voice_id)
        stream = await self.tts.open_stream(spoken, voice_id=choice.voice_id, options=options)
        return stream, lang, choice

    # --- Metadata -------------------------------------------------------------------------
    async def _record(
        self,
        spoken: str,
        language: Language,
        language_source: str,
        choice: VoiceChoice,
        context: str,
        *,
        result: SynthesisResult | None = None,
        stored: StoredAudio | None = None,
        error: ProviderError | None = None,
    ) -> str | None:
        if self.log is None:
            return None
        voice = choice.voice
        record = TtsGenerationRecord(
            status="error" if error else "ok",
            context=context,
            text=TextMeta(
                chars=len(spoken),
                sha256=hashlib.sha256(spoken.encode("utf-8")).hexdigest(),
                text=spoken if self._log_text else None,
            ),
            language=LanguageMeta(code=language.value, source=language_source),  # type: ignore[arg-type]
            voice=VoiceMeta(
                id=choice.voice_id,
                name=voice.name if voice else None,
                native_language=voice.language if voice else None,
                source=choice.source,
                accent_note=choice.accent_note,
                provider_fallback=bool(result and result.voice_fallback),
            ),
            audio=(
                AudioMeta(
                    audio_id=stored.audio_id if stored else None,
                    format=result.output_format,
                    content_type=result.content_type,
                    sample_rate=result.sample_rate,
                    size_bytes=len(result.audio),
                    duration_seconds=result.duration_seconds,
                )
                if result
                else None
            ),
            provider=(
                ProviderMeta(
                    name=result.provider,
                    endpoint=result.endpoint,
                    request_id=result.request_id,
                    chars_billed=result.chars_billed,
                )
                if result
                else ProviderMeta(name=self.tts.name, request_id=error.request_id if error else None)
            ),
            latency=(
                LatencyMeta(
                    api_ms=result.latency_ms,
                    total_ms=result.total_latency_ms,
                    attempts=result.attempts,
                    chars_per_second=(
                        round(len(spoken) / (result.latency_ms / 1000), 1)
                        if result.latency_ms
                        else None
                    ),
                )
                if result
                else None
            ),
            error=(
                ErrorMeta(code=error.code, message=error.message, upstream_status=error.upstream_status)
                if error
                else None
            ),
        )
        try:
            await self.log.append(record)
        except OSError:
            logger.exception("Could not write TTS metadata record")
            return None
        return record.record_id
