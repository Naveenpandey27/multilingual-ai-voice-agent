"""Sonex Labs Valmiki speech-to-text service.

Implements ``POST /v1/transcribe`` exactly as documented in the Sonex Labs OpenAPI spec
(https://docs.sonexlabs.com/openapi.json) and on
https://www.sonexlabs.com/developers/speech-to-text:

=====================  ==========================================================
Endpoint               ``POST https://api.sonexlabs.com/v1/transcribe``
Auth                   ``Authorization: Bearer vsk_...`` (set on the shared client)
Request                ``multipart/form-data`` with the audio in field ``file``
                       (raw body with a matching Content-Type is also accepted)
Formats                WAV, MP3, FLAC, OGG, Opus, WebM, AAC, M4A
Limits                 10 MB and 10 minutes per file
Language               detected automatically, including mid-sentence switches;
                       there is **no** language parameter and **no** language field
                       in the response
Response               ``{text, duration_seconds, model, request_id, seconds_billed}``
Errors                 400 unreadable audio, 401 bad key, 402 no balance,
                       413 too large/long, 415 unsupported format, 429 rate limit
                       (``Retry-After``), 503 busy
Rate limits            5 req/s burst, 120 req/min sustained, per tenant
Idempotency            ``Idempotency-Key`` header; a repeat within 10 minutes returns
                       the original transcript with ``seconds_billed = 0``
=====================  ==========================================================

Privacy: neither the API key nor audio content (nor the user's filename) is ever logged.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
import uuid

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from app.audio.transcode import convert_to_wav, transcoding_available
from app.audio.validation import AudioFormat, AudioInput
from app.core.config import SONEX_STT_MAX_BYTES, SONEX_STT_MAX_SECONDS
from app.core.errors import (
    AudioTooLargeError,
    AudioValidationError,
    ProviderError,
    ProviderRequestError,
    UnsupportedAudioFormatError,
)
from app.services.http import RequestStats, RetryPolicy, Sleep, send_with_retries, provider_request_id
from app.services.stt.base import SpeechToTextService, TranscriptionResult

logger = logging.getLogger(__name__)

TRANSCRIBE_PATH = "/v1/transcribe"
PROVIDER_LABEL = "Sonex Valmiki"


class ValmikiTranscription(BaseModel):
    """Response schema ``Transcription`` from the Sonex OpenAPI spec.

    ``extra="allow"`` keeps any field Sonex adds later (for example language metadata)
    without us guessing its name; it surfaces as ``provider_metadata``.
    """

    model_config = ConfigDict(extra="allow")

    text: str
    duration_seconds: float
    model: str
    request_id: str
    seconds_billed: float | None = None


_AUDIO_ERRORS: dict[int, type[AudioValidationError]] = {
    400: AudioValidationError,
    413: AudioTooLargeError,
    415: UnsupportedAudioFormatError,
}


def _as_audio_error(exc: ProviderRequestError, audio: AudioInput) -> AudioValidationError | None:
    """Turn Valmiki's audio rejections into client-facing validation errors.

    The message names the format we detected, because "could not be processed" alone
    does not tell the user whether to re-record or to convert the file.
    """
    error_type = _AUDIO_ERRORS.get(exc.upstream_status or 0)
    if error_type is None:
        return None
    reason = exc.upstream_message or "the audio could not be processed"
    kind = audio.format.value.upper()
    return error_type(f"Valmiki could not read this {kind} file ({audio.size_bytes:,} bytes): {reason}")


class ValmikiService(SpeechToTextService):
    """Speech-to-text with Sonex Labs Valmiki."""

    name = "sonex-valmiki"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        retry_policy: RetryPolicy | None = None,
        sleep: Sleep = asyncio.sleep,
        convert_rejected_audio: bool = True,
    ) -> None:
        """
        Args:
            client: HTTP client with the Sonex base URL and bearer token configured
                (see :func:`app.services.http.build_http_client`).
            retry_policy: Backoff for timeouts, 429 and 5xx responses.
            sleep: Injected for tests so retries do not actually wait.
            convert_rejected_audio: If Valmiki cannot read a compressed file (MP3, M4A,
                OGG, ...), convert it to 16 kHz WAV and try once more. Needs PyAV.
        """
        self._client = client
        self._policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._convert = convert_rejected_audio and transcoding_available()

    def _should_convert(self, audio: AudioInput, error: AudioValidationError) -> bool:
        # Only "cannot read" rejections (400/415) of compressed files. A 413 means too
        # large or long, which a bigger WAV would not fix.
        return (
            self._convert
            and audio.format is not AudioFormat.WAV
            and not isinstance(error, AudioTooLargeError)
        )

    async def transcribe(self, audio: AudioInput) -> TranscriptionResult:
        """Upload ``audio`` to Valmiki and return the transcript with request metadata.

        The original file is always sent first. If Valmiki rejects a compressed file as
        unreadable, it is converted to WAV and sent once more (``converted_from`` in the
        result says so); the rejected request is not retried in its original form.

        One ``Idempotency-Key`` is generated per call and reused for every retry, so a
        retried upload is never billed twice.

        Raises:
            AudioValidationError: Valmiki could not read the audio (400), or it is too
                large or long (413), or the format is unsupported (415).
            ProviderAuthError: the API key is missing or invalid (401).
            ProviderQuotaError: insufficient balance (402).
            ProviderRateLimitError: still rate-limited after retries (429).
            ProviderUnavailableError: timeouts, network errors or 5xx after retries.
            ProviderError: the response did not match the documented schema.
        """
        started = time.perf_counter()
        try:
            return await self._transcribe_once(audio)
        except AudioValidationError as rejected:
            if not self._should_convert(audio, rejected):
                raise
            logger.warning(
                "Valmiki rejected %s audio (%s); converting to WAV and retrying once",
                audio.format.value,
                rejected.code,
            )
            try:
                wav = await convert_to_wav(
                    audio, max_seconds=SONEX_STT_MAX_SECONDS, max_bytes=SONEX_STT_MAX_BYTES
                )
            except AudioValidationError as failed:
                raise type(failed)(
                    f"{rejected.message} Converting it to WAV did not work either: {failed.message}"
                ) from rejected
            result = await self._transcribe_once(wav)
            return dataclasses.replace(
                result,
                converted_from=audio.format.value,
                attempts=result.attempts + 1,
                total_latency_ms=round((time.perf_counter() - started) * 1000, 1),
            )

    async def _transcribe_once(self, audio: AudioInput) -> TranscriptionResult:
        """One upload (with network retries) of ``audio`` as it is."""
        stats = RequestStats()
        try:
            response = await send_with_retries(
                self._client,
                "POST",
                TRANSCRIBE_PATH,
                provider=PROVIDER_LABEL,
                policy=self._policy,
                sleep=self._sleep,
                stats=stats,
                files={"file": (audio.filename, audio.data, audio.content_type)},
                headers={"Idempotency-Key": uuid.uuid4().hex},
            )
        except ProviderRequestError as exc:
            audio_error = _as_audio_error(exc, audio)
            if audio_error is None:
                raise
            raise audio_error from exc

        try:
            payload = ValmikiTranscription.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise ProviderError(
                "Sonex Valmiki returned a response that does not match its documented schema.",
                provider=PROVIDER_LABEL,
                upstream_status=response.status_code,
                request_id=provider_request_id(response),
            ) from exc

        extras = dict(payload.model_extra or {})
        if extras:
            logger.info("Valmiki returned undocumented fields: %s", sorted(extras))

        result = TranscriptionResult(
            text=payload.text,
            duration_seconds=payload.duration_seconds,
            model=payload.model,
            provider=self.name,
            request_id=payload.request_id,
            seconds_billed=payload.seconds_billed,
            provider_language=None,  # not part of Valmiki's documented response
            latency_ms=stats.last_attempt_ms,
            total_latency_ms=stats.total_ms,
            attempts=stats.attempts,
            provider_metadata=extras,
        )
        # Metadata only: no transcript text, filename or audio bytes in logs.
        logger.info(
            "Valmiki transcribed %.2fs %s audio in %.0f ms (attempts=%d, rtf=%s, "
            "chars=%d, request_id=%s, billed=%s)",
            payload.duration_seconds,
            audio.format.value,
            stats.last_attempt_ms or 0,
            stats.attempts,
            result.real_time_factor,
            len(payload.text),
            payload.request_id,
            payload.seconds_billed,
        )
        return result
