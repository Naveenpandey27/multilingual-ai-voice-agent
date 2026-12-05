"""Sonex Labs Pāṇini text-to-speech service.

Implements the endpoints documented in the Sonex Labs OpenAPI spec
(https://docs.sonexlabs.com/openapi.json) and on
https://www.sonexlabs.com/developers/text-to-speech:

========================  =========================================================
``POST /v1/speech``       complete audio file; ``text`` max 5,000 characters
``POST /v1/speech/stream`` chunked audio, sentence by sentence; max 20,000 characters;
                          always WAV/PCM (``output_format`` ignored); honours
                          ``Idempotency-Key`` (retries within 10 min not re-billed)
``GET /v1/voices``        platform voices + the account's cloned voices
Auth                      ``Authorization: Bearer vsk_...``
Body                      ``text`` (required), ``voice_id``, ``language`` (accepted
                          but has **no effect**: Pāṇini reads the language from the
                          text), ``speed`` 0.5-2.0, ``output_format`` wav | mp3 | ogg |
                          opus | mulaw, ``sample_rate`` 8000 | 16000 | 22050 | 24000 |
                          44100 | 48000
Headers                   ``X-Request-Id``, ``X-Chars-Billed``, ``X-Voice-Fallback``
                          (unknown ``voice_id`` -> default voice, not an error),
                          ``X-Voice-Fallback-Reason``
Errors                    401 key, 402 balance, 422 invalid input, 429 rate limit
                          (``Retry-After``)
Billing                   per character; failed/timed-out requests are not billed
========================  =========================================================

Voices: a voice is one speaker. Any voice can read any supported language, but the
accent is the speaker's. Choosing a voice per language is a business decision and
lives in :mod:`app.speech.voices`, not here.

Privacy: the API key, the text and the audio are never logged, only sizes and timings.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

import httpx
from pydantic import BaseModel, ValidationError

from app.audio.wav import finalize_streamed_wav, pcm_wav_duration_seconds
from app.core.errors import (
    EmptyTextError,
    ProviderError,
    ProviderRequestError,
    ProviderUnavailableError,
    SynthesisRejectedError,
    TextTooLongError,
)
from app.services.http import RequestStats, RetryPolicy, Sleep, send_with_retries, provider_request_id
from app.services.tts.base import (
    SpeechStream,
    SynthesisOptions,
    SynthesisResult,
    TextToSpeechService,
    VoiceInfo,
)

logger = logging.getLogger(__name__)

SPEECH_PATH = "/v1/speech"
STREAM_PATH = "/v1/speech/stream"
VOICES_PATH = "/v1/voices"
PROVIDER_LABEL = "Sonex Panini"

SPEECH_MAX_CHARS = 5000
STREAM_MAX_CHARS = 20000
SPEED_RANGE = (0.5, 2.0)
SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 44100, 48000})
FORMAT_CONTENT_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",  # Opus in an Ogg container
    "mulaw": "audio/wav",  # G.711 mu-law in a WAV container
}


class _PaniniVoice(BaseModel):
    """Response schema ``Voice`` from the Sonex OpenAPI spec (the fields we use)."""

    id: str
    name: str
    language: str | None = None
    gender: str | None = None
    type: str | None = None
    preview_url: str | None = None
    tags: list[str] = []


def _header_int(response: httpx.Response, name: str) -> int | None:
    value = response.headers.get(name, "")
    return int(value) if value.isdigit() else None


def _fallback(response: httpx.Response) -> tuple[bool, str | None]:
    if response.headers.get("X-Voice-Fallback", "").lower() != "true":
        return False, None
    return True, response.headers.get("X-Voice-Fallback-Reason")


class PaniniTTSService(TextToSpeechService):
    """Text-to-speech with Sonex Labs Pāṇini."""

    name = "sonex-panini"
    max_chars = STREAM_MAX_CHARS  # longer than 5,000 characters is routed to the stream endpoint

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        default_voice_id: str | None = None,
        output_format: str = "mp3",
        sample_rate: int = 24000,
        speed: float = 1.0,
        retry_policy: RetryPolicy | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        """
        Args:
            client: HTTP client with the Sonex base URL and bearer token configured.
            default_voice_id: Voice used when none is requested; ``None`` lets Pāṇini
                pick its platform default.
            output_format: Default format for ``/v1/speech``.
            sample_rate: Default output sample rate in Hz.
            speed: Default speaking rate (0.5-2.0).
            retry_policy: Backoff for timeouts, 429 and 5xx responses.
            sleep: Injected for tests so retries do not actually wait.
        """
        self._client = client
        self._default_voice_id = default_voice_id
        self._defaults = SynthesisOptions("mp3", 24000, 1.0)
        self._defaults = self._resolve(SynthesisOptions(output_format, sample_rate, speed))
        self._policy = retry_policy or RetryPolicy()
        self._sleep = sleep

    # --- Request building -----------------------------------------------------------------
    def _resolve(self, options: SynthesisOptions | None) -> SynthesisOptions:
        """Merge ``options`` over the defaults and validate against the documented ranges."""
        base = self._defaults
        options = options or SynthesisOptions()
        fmt = options.output_format or base.output_format
        rate = options.sample_rate or base.sample_rate
        speed = options.speed if options.speed is not None else base.speed
        if fmt not in FORMAT_CONTENT_TYPES:
            raise ValueError(f"output_format must be one of {sorted(FORMAT_CONTENT_TYPES)}")
        if rate not in SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {sorted(SAMPLE_RATES)}")
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise ValueError("speed must be between 0.5 and 2.0")
        return SynthesisOptions(fmt, rate, speed)

    def _body(self, text: str, voice_id: str | None, options: SynthesisOptions) -> dict[str, object]:
        body: dict[str, object] = {
            "text": text,
            "language": "auto",  # documented default; Pāṇini detects language from text
            "speed": options.speed,
            "output_format": options.output_format,
            "sample_rate": options.sample_rate,
        }
        if voice_id:
            body["voice_id"] = voice_id
        return body

    @staticmethod
    def _check_text(text: str, limit: int) -> str:
        if not text or not text.strip():
            raise EmptyTextError("There is no text to synthesize.")
        if len(text) > limit:
            raise TextTooLongError(f"Text is {len(text)} characters; the limit is {limit}.")
        return text

    @staticmethod
    def _rejected(exc: ProviderRequestError) -> ProviderError:
        if exc.upstream_status == 422:
            return SynthesisRejectedError(
                f"Panini rejected the request: {exc.upstream_message or 'invalid input'}",
                provider=exc.provider,
                upstream_status=422,
                upstream_code=exc.upstream_code,
                upstream_message=exc.upstream_message,
                request_id=exc.request_id,
            )
        return exc

    # --- Synthesis ------------------------------------------------------------------------
    async def synthesize(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
    ) -> SynthesisResult:
        """Synthesize ``text`` and return the complete audio.

        Text up to 5,000 characters uses ``POST /v1/speech`` in the requested format.
        Longer text (up to 20,000) is synthesized via ``POST /v1/speech/stream`` and
        returned as one WAV file, because that endpoint only produces WAV/PCM.
        """
        self._check_text(text, STREAM_MAX_CHARS)
        resolved = self._resolve(options)
        voice = voice_id or self._default_voice_id
        if len(text) > SPEECH_MAX_CHARS:
            return await self._synthesize_via_stream(text, voice, resolved)

        stats = RequestStats()
        try:
            response = await send_with_retries(
                self._client,
                "POST",
                SPEECH_PATH,
                provider=PROVIDER_LABEL,
                policy=self._policy,
                sleep=self._sleep,
                stats=stats,
                json=self._body(text, voice, resolved),
            )
        except ProviderRequestError as exc:
            raise self._rejected(exc) from exc

        if not response.content:
            raise ProviderError(
                "Panini returned empty audio.",
                provider=PROVIDER_LABEL,
                upstream_status=response.status_code,
                request_id=provider_request_id(response),
            )
        fallback, reason = _fallback(response)
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        fmt = resolved.output_format or "mp3"
        result = SynthesisResult(
            audio=response.content,
            content_type=content_type or FORMAT_CONTENT_TYPES[fmt],
            output_format=fmt,
            provider=self.name,
            sample_rate=resolved.sample_rate,
            request_id=provider_request_id(response),
            chars_billed=_header_int(response, "X-Chars-Billed"),
            voice_id=voice,
            voice_fallback=fallback,
            voice_fallback_reason=reason,
            duration_seconds=pcm_wav_duration_seconds(response.content) if fmt == "wav" else None,
            endpoint=SPEECH_PATH,
            latency_ms=stats.last_attempt_ms,
            total_latency_ms=stats.total_ms,
            attempts=stats.attempts,
        )
        self._log(result, len(text))
        return result

    async def open_stream(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        options: SynthesisOptions | None = None,
        idempotency_key: str | None = None,
    ) -> SpeechStream:
        """Start ``POST /v1/speech/stream``. Audio is WAV: header first, then raw PCM.

        Retries (429, 5xx, timeouts) happen only before audio starts flowing.
        """
        self._check_text(text, STREAM_MAX_CHARS)
        resolved = self._resolve(options)
        voice = voice_id or self._default_voice_id
        stats = RequestStats()
        try:
            response = await send_with_retries(
                self._client,
                "POST",
                STREAM_PATH,
                provider=PROVIDER_LABEL,
                policy=self._policy,
                sleep=self._sleep,
                stats=stats,
                stream=True,
                json=self._body(text, voice, resolved),
                headers={"Idempotency-Key": idempotency_key or uuid.uuid4().hex},
            )
        except ProviderRequestError as exc:
            raise self._rejected(exc) from exc

        fallback, _ = _fallback(response)
        return SpeechStream(
            chunks=response.aiter_bytes(),
            content_type="audio/wav",
            sample_rate=resolved.sample_rate,
            provider=self.name,
            request_id=provider_request_id(response),
            chars_billed=_header_int(response, "X-Chars-Billed"),
            voice_id=voice,
            voice_fallback=fallback,
            headers_latency_ms=stats.last_attempt_ms,
            _close=response.aclose,
        )

    async def _synthesize_via_stream(
        self, text: str, voice: str | None, options: SynthesisOptions
    ) -> SynthesisResult:
        """Collect a full stream into one WAV. A dropped stream is retried with the same
        ``Idempotency-Key``, which Sonex documents as not billed again."""
        key = uuid.uuid4().hex
        started = time.perf_counter()
        for attempt in range(self._policy.max_retries + 1):
            attempt_started = time.perf_counter()
            stream = await self.open_stream(
                text, voice_id=voice, options=options, idempotency_key=key
            )
            try:
                chunks = [chunk async for chunk in stream.chunks]
                break
            except httpx.TransportError as exc:
                if attempt == self._policy.max_retries:
                    raise ProviderUnavailableError(
                        "Panini stream was interrupted.", provider=PROVIDER_LABEL
                    ) from exc
                logger.warning("Panini stream interrupted; retrying with the same idempotency key")
                await self._sleep(self._policy.backoff(attempt))
            finally:
                await stream.aclose()

        audio = finalize_streamed_wav(b"".join(chunks))
        if not audio:
            raise ProviderError("Panini returned empty audio.", provider=PROVIDER_LABEL)
        now = time.perf_counter()
        result = SynthesisResult(
            audio=audio,
            content_type="audio/wav",
            output_format="wav",
            provider=self.name,
            sample_rate=options.sample_rate,
            request_id=stream.request_id,
            chars_billed=stream.chars_billed,
            voice_id=voice,
            voice_fallback=stream.voice_fallback,
            duration_seconds=pcm_wav_duration_seconds(audio),
            endpoint=STREAM_PATH,
            latency_ms=round((now - attempt_started) * 1000, 1),
            total_latency_ms=round((now - started) * 1000, 1),
            attempts=attempt + 1,
        )
        self._log(result, len(text))
        return result

    def _log(self, result: SynthesisResult, chars: int) -> None:
        # Sizes and timings only: never the text, the audio or the key.
        logger.info(
            "Panini synthesized %d chars -> %d bytes %s via %s in %.0f ms "
            "(attempts=%d, voice=%s, fallback=%s, billed=%s, request_id=%s)",
            chars,
            len(result.audio),
            result.output_format,
            result.endpoint,
            result.latency_ms or 0,
            result.attempts,
            result.voice_id or "default",
            result.voice_fallback,
            result.chars_billed,
            result.request_id,
        )
        if result.voice_fallback:
            logger.warning(
                "Voice %r not recognised by Sonex; default voice used (%s)",
                result.voice_id,
                result.voice_fallback_reason or "no reason given",
            )

    # --- Voices ---------------------------------------------------------------------------
    async def list_voices(self) -> list[VoiceInfo]:
        """Platform voices and the account's cloned voices (``GET /v1/voices``, not billed)."""
        response = await send_with_retries(
            self._client,
            "GET",
            VOICES_PATH,
            provider=PROVIDER_LABEL,
            policy=self._policy,
            sleep=self._sleep,
        )
        try:
            voices = [_PaniniVoice.model_validate(item) for item in response.json()]
        except (ValueError, TypeError, ValidationError) as exc:
            raise ProviderError("Sonex returned an unexpected voice list.", provider=self.name) from exc
        return [VoiceInfo(**voice.model_dump()) for voice in voices]
