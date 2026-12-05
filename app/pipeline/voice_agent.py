"""The end-to-end voice pipeline.

::

    audio ─► [validation] ─► [transcription: Valmiki] ─► [llm: ConversationManager]
          ─► [tts: SpeechGenerator / Pāṇini] ─► text + audio + metadata

Processing is upload-and-wait: each stage starts when the previous one has finished.
Nothing is streamed to the user while the turn is running.

Every stage is a separate, independently testable component (``SpeechToTextService``,
``ConversationManager``, ``SpeechGenerator``); this class only sequences them, measures
them and decides what survives a failure:

* transcription fails      -> the error is raised (there is nothing to keep);
* the LLM fails            -> status ``failed``, **the transcript is returned**;
* speech synthesis fails   -> status ``partial``, transcript and reply text are returned.

Every turn gets a unique ``request_id`` and one :class:`PipelineMetadata` record,
returned to the caller and appended to the pipeline log.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TypeVar

from app.audio.validation import AudioInput
from app.conversation.manager import ConversationManager, ConversationReply
from app.conversation.models import new_id
from app.core.errors import (
    ConfigurationError,
    NoSpeechDetectedError,
    ProviderError,
    VoiceAgentError,
)
from app.core.jsonl import JsonlLog
from app.language.detector import LanguageDetectionResult, detect_language
from app.language.normalizer import normalize_text
from app.pipeline.metadata import (
    LanguageMetadata,
    PipelineMetadata,
    StageError,
    StageMetadata,
    StageName,
)
from app.services.llm.service import LLMService
from app.services.stt.base import SpeechToTextService, TranscriptionResult
from app.services.tts.base import SynthesisOptions, TextToSpeechService, VoiceInfo
from app.speech.generator import GeneratedSpeech, SpeechGenerator

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """A normalized transcript with its detected language."""

    text: str
    language: LanguageDetectionResult
    transcription: TranscriptionResult


@dataclass(slots=True)
class TurnResult:
    """Everything produced by one turn. Fields after a failed stage stay ``None``."""

    metadata: PipelineMetadata
    transcript: str
    transcription: TranscriptionResult | None = None
    reply: ConversationReply | None = None
    speech: GeneratedSpeech | None = None

    @property
    def request_id(self) -> str:
        return self.metadata.request_id

    @property
    def conversation_id(self) -> str | None:
        return self.metadata.conversation_id

    @property
    def status(self) -> str:
        return self.metadata.status

    @property
    def reply_text(self) -> str | None:
        return self.reply.text if self.reply else None


@dataclass
class _Run:
    """Mutable bookkeeping for one turn."""

    metadata: PipelineMetadata
    started: float = field(default_factory=time.perf_counter)

    def stage(
        self,
        name: StageName,
        started: float,
        *,
        error: VoiceAgentError | None = None,
        provider_latency_ms: float | None = None,
        attempts: int | None = None,
    ) -> None:
        self.metadata.stages[name] = StageMetadata(
            status="error" if error else "ok",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            provider_latency_ms=provider_latency_ms,
            attempts=attempts,
        )
        if error is not None:
            self.metadata.errors.append(StageError.from_exception(name, error))

    def skip(self, name: StageName) -> None:
        self.metadata.stages[name] = StageMetadata(status="skipped")

    def finish(self) -> PipelineMetadata:
        self.metadata.total_ms = round((time.perf_counter() - self.started) * 1000, 1)
        return self.metadata


class VoiceAgent:
    """Sequences STT, the conversation engine and TTS, and measures every stage."""

    def __init__(
        self,
        *,
        stt: SpeechToTextService | None,
        conversations: ConversationManager,
        speech: SpeechGenerator | None,
        log: JsonlLog[PipelineMetadata] | None = None,
        max_concurrent_turns: int = 4,
    ) -> None:
        """
        Args:
            stt: Speech-to-text; ``None`` disables voice input.
            conversations: The conversation engine (owns the LLM).
            speech: Speech generation; ``None`` disables spoken replies.
            log: Where turn metadata is appended (``None``: not logged).
            max_concurrent_turns: Turns processed at once; further turns wait.
        """
        self.stt = stt
        self.conversations = conversations
        self.speech = speech
        self.log = log
        self._slots = asyncio.Semaphore(max_concurrent_turns)

    # --- Introspection --------------------------------------------------------------------
    @property
    def llm(self) -> LLMService | None:
        return self.conversations.llm

    @property
    def tts(self) -> TextToSpeechService | None:
        """The underlying TTS provider, if speech generation is configured."""
        return self.speech.tts if self.speech else None

    @staticmethod
    def _require(service: T | None, what: str) -> T:
        if service is None:
            raise ConfigurationError(
                f"{what} is not configured. Check the backend's environment variables."
            )
        return service

    # --- Individual stages (usable on their own) ------------------------------------------
    async def transcribe(self, audio: AudioInput) -> TranscriptResult:
        """Transcribe audio, normalize the text and detect its language.

        An empty ``text`` (no intelligible speech) is a valid result here, matching
        Valmiki's own behaviour; callers decide whether that is an error.
        """
        stt = self._require(self.stt, "Speech-to-text")
        transcription = await stt.transcribe(audio)
        text = normalize_text(transcription.text)
        return TranscriptResult(
            text=text, language=detect_language(text), transcription=transcription
        )

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
        persist: bool = False,
    ) -> GeneratedSpeech:
        """Convert arbitrary text to speech with language-aware voice selection."""
        speech = self._require(self.speech, "Text-to-speech")
        return await speech.generate(
            text, language=language, voice_id=voice_id, options=options, persist=persist
        )

    async def list_voices(self) -> list[VoiceInfo]:
        """Voices offered by the configured TTS provider (cached)."""
        return await self._require(self.speech, "Text-to-speech").voices.catalog.voices()

    # --- Full turns -----------------------------------------------------------------------
    async def voice_turn(
        self,
        audio: AudioInput,
        *,
        conversation_id: str | None = None,
        language: str | None = None,
        voice_id: str | None = None,
        synthesize: bool = True,
        options: SynthesisOptions | None = None,
        validation_ms: float | None = None,
    ) -> TurnResult:
        """Speech in -> transcript, reply text and reply audio out.

        Args:
            audio: Validated audio.
            conversation_id: Conversation to continue; a new one if ``None``.
            language: Reply-language choice (``hi``/``en``/``hinglish``/``auto``/``None``).
            voice_id: Explicit Pāṇini voice; otherwise chosen per reply language.
            synthesize: Generate reply audio.
            options: Audio format/sample-rate/speed overrides.
            validation_ms: Time already spent validating the upload, for the metadata.

        Raises:
            NoSpeechDetectedError: the audio contained no intelligible speech.
            ProviderError / ConfigurationError: transcription failed.
        """
        run = _Run(PipelineMetadata(
            request_id=new_id(), conversation_id=conversation_id, source="voice", status="failed"
        ))
        run.metadata.input_audio_seconds = audio.duration_seconds
        if validation_ms is not None:
            run.metadata.stages["validation"] = StageMetadata(status="ok", latency_ms=validation_ms)

        async with self._slots:
            started = time.perf_counter()
            try:
                transcript = await self.transcribe(audio)
            except VoiceAgentError as exc:
                run.stage("transcription", started, error=exc)
                await self._log(run.finish())
                raise
            t = transcript.transcription
            run.stage(
                "transcription",
                started,
                provider_latency_ms=t.latency_ms,
                attempts=t.attempts,
            )
            meta = run.metadata
            meta.input_audio_seconds = t.duration_seconds or audio.duration_seconds
            meta.transcript_chars = len(transcript.text)
            meta.usage.stt_seconds_billed = t.seconds_billed
            meta.providers.stt, meta.providers.stt_model = t.provider, t.model
            meta.providers.stt_request_id = t.request_id
            meta.providers.stt_converted_from = t.converted_from
            meta.language.provider_reported = t.provider_language

            if not transcript.text:
                exc = NoSpeechDetectedError("No speech was detected in the audio. Please try again.")
                meta.errors.append(StageError.from_exception("transcription", exc))
                await self._log(run.finish())
                raise exc

            result = TurnResult(metadata=meta, transcript=transcript.text, transcription=t)
            return await self._respond(
                run,
                result,
                language=language,
                voice_id=voice_id,
                synthesize=synthesize,
                options=options,
                user_metadata={
                    "input": "voice",
                    "audio_seconds": meta.input_audio_seconds,
                    "stt_latency_ms": t.latency_ms,
                },
            )

    async def text_turn(
        self,
        text: str,
        *,
        conversation_id: str | None = None,
        language: str | None = None,
        voice_id: str | None = None,
        synthesize: bool = True,
        options: SynthesisOptions | None = None,
    ) -> TurnResult:
        """Typed message in -> reply text (and audio). Also used to retry a turn whose
        reply failed, without paying for transcription again."""
        run = _Run(PipelineMetadata(
            request_id=new_id(), conversation_id=conversation_id, source="text", status="failed"
        ))
        run.skip("transcription")
        text = normalize_text(text)
        run.metadata.transcript_chars = len(text)
        async with self._slots:
            return await self._respond(
                run,
                TurnResult(metadata=run.metadata, transcript=text),
                language=language,
                voice_id=voice_id,
                synthesize=synthesize,
                options=options,
                user_metadata={"input": "text"},
            )

    # --- Internals ------------------------------------------------------------------------
    async def _respond(
        self,
        run: _Run,
        result: TurnResult,
        *,
        language: str | None,
        voice_id: str | None,
        synthesize: bool,
        options: SynthesisOptions | None,
        user_metadata: dict[str, object],
    ) -> TurnResult:
        meta = run.metadata
        # Resolve the conversation first so even a failed turn reports its ID.
        conversation = await self.conversations.memory.get_or_create(meta.conversation_id)
        meta.conversation_id = conversation.conversation_id

        # --- LLM -----------------------------------------------------------------------
        started = time.perf_counter()
        try:
            reply = await self.conversations.respond(
                result.transcript,
                conversation_id=meta.conversation_id,
                provider_language=meta.language.provider_reported,
                language=language,
                request_id=meta.request_id,
                user_metadata=user_metadata,
                commit=False,
            )
        except (ProviderError, ConfigurationError) as exc:
            # Keep the transcript: the client can show it and retry via text_turn.
            run.stage("llm", started, error=exc)
            run.skip("tts")
            logger.warning("Reply generation failed; returning the transcript only: %s", exc.message)
            await self._log(run.finish())
            return result
        except VoiceAgentError as exc:  # invalid input (empty message, bad language code)
            run.stage("llm", started, error=exc)
            await self._log(run.finish())
            raise
        run.stage("llm", started, provider_latency_ms=reply.llm.latency_ms)
        result.reply = reply
        meta.conversation_id = reply.conversation.conversation_id
        meta.reply_chars = len(reply.text)
        decision = reply.language
        meta.language = LanguageMetadata(
            utterance=decision.utterance_language.value,
            reply=decision.reply_language.value,
            source=decision.source,
            script=decision.script,
            provider_reported=meta.language.provider_reported,
            reply_consistent=reply.formatted.language_consistent,
            notes=list(decision.notes),
        )
        usage = reply.llm.usage
        meta.usage.llm_prompt_tokens = usage.prompt_tokens
        meta.usage.llm_completion_tokens = usage.completion_tokens
        meta.usage.llm_total_tokens = usage.total_tokens
        meta.providers.llm, meta.providers.llm_model = reply.llm.provider, reply.llm.model
        meta.providers.llm_request_id = reply.llm.request_id
        meta.providers.llm_route, meta.providers.llm_route_reason = reply.llm.route, reply.llm.route_reason
        if reply.llm.escalation_usage is not None:
            meta.usage.llm_escalation_tokens = reply.llm.escalation_usage.total_tokens
        meta.status = "completed"

        # --- TTS -----------------------------------------------------------------------
        audio_meta: dict[str, object] = {}
        if not synthesize:
            run.skip("tts")
        else:
            started = time.perf_counter()
            try:
                speech = self._require(self.speech, "Text-to-speech")
                # Pick the voice for the language the reply is actually in.
                target = decision.reply_language.value if reply.formatted.language_consistent else None
                generated = await speech.generate(
                    reply.text,
                    language=target,
                    voice_id=voice_id,
                    options=options,
                    context="voice_turn",
                    persist=True,
                )
            except VoiceAgentError as exc:
                # A TTS failure must not lose the reply: return the text and the error.
                run.stage("tts", started, error=exc)
                meta.status = "partial"
                logger.warning("Speech synthesis failed; returning text only: %s", exc.message)
            else:
                r = generated.result
                run.stage("tts", started, provider_latency_ms=r.latency_ms, attempts=r.attempts)
                result.speech = generated
                meta.output_audio_seconds = r.duration_seconds
                meta.usage.tts_chars_billed = r.chars_billed
                meta.providers.tts, meta.providers.tts_voice_id = r.provider, generated.voice.voice_id
                meta.providers.tts_request_id = r.request_id
                if generated.stored is not None:
                    audio_meta = {
                        "audio": {
                            "audio_id": generated.stored.audio_id,
                            "expires_at": generated.stored.expires_at.isoformat(),
                            "content_type": r.content_type,
                            "format": r.output_format,
                            "voice_id": generated.voice.voice_id,
                            "duration_seconds": r.duration_seconds,
                        }
                    }

        run.finish()
        result.reply = await self.conversations.commit(
            reply,
            assistant_metadata={
                **audio_meta,
                "pipeline": {
                    "status": meta.status,
                    "stages_ms": {k: v.latency_ms for k, v in meta.stages.items()},
                    "total_ms": meta.total_ms,
                },
            },
        )
        run.finish()  # include the time spent saving the exchange
        await self._log(meta)
        logger.info(
            "Turn %s %s in %.0f ms (%s)",
            meta.request_id,
            meta.status,
            meta.total_ms or 0,
            ", ".join(f"{k}={v.latency_ms}" for k, v in meta.stages.items() if v.latency_ms is not None),
        )
        return result

    async def _log(self, metadata: PipelineMetadata) -> None:
        if self.log is None:
            return
        try:
            await self.log.append(metadata)
        except OSError:
            logger.exception("Could not write pipeline metadata")
