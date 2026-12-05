"""Domain exceptions.

Every exception carries an HTTP status and a stable machine-readable ``code`` so the API
layer can turn it into a consistent JSON error envelope without knowing the details.
"""

from __future__ import annotations


class VoiceAgentError(Exception):
    """Base class for all expected application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


# --- Configuration ------------------------------------------------------------------------
class ConfigurationError(VoiceAgentError):
    """A required service is not configured (for example a missing API key)."""

    status_code = 503
    code = "service_not_configured"


# --- Input validation ---------------------------------------------------------------------
class AudioValidationError(VoiceAgentError):
    """The uploaded audio is empty, corrupt or otherwise unusable."""

    status_code = 400
    code = "invalid_audio"


class AudioTooLargeError(AudioValidationError):
    """The audio exceeds the size or duration limit."""

    status_code = 413
    code = "audio_too_large"


class UnsupportedAudioFormatError(AudioValidationError):
    """The audio container/codec is not supported."""

    status_code = 415
    code = "unsupported_audio_format"


class TextTooLongError(VoiceAgentError):
    """Text exceeds the speech-synthesis limit."""

    status_code = 422
    code = "text_too_long"


class EmptyTextError(VoiceAgentError):
    """There is nothing to speak (empty or whitespace/markup-only text)."""

    status_code = 422
    code = "empty_text"


class UnsupportedLanguageError(VoiceAgentError):
    """The text's language is outside what this assistant supports."""

    status_code = 422
    code = "unsupported_language"


class UnknownVoiceError(VoiceAgentError):
    """The requested voice does not exist for this account."""

    status_code = 422
    code = "unknown_voice"


class AudioNotFoundError(VoiceAgentError):
    """Generated audio does not exist or has expired."""

    status_code = 404
    code = "audio_not_found"


class NoSpeechDetectedError(VoiceAgentError):
    """Transcription succeeded but found no intelligible speech."""

    status_code = 422
    code = "no_speech_detected"


class EmptyMessageError(VoiceAgentError):
    """A typed or transcribed message is empty after normalization."""

    status_code = 422
    code = "empty_message"


# --- Conversations ------------------------------------------------------------------------
class ConversationNotFoundError(VoiceAgentError):
    status_code = 404
    code = "conversation_not_found"


class InvalidConversationIdError(VoiceAgentError):
    status_code = 422
    code = "invalid_conversation_id"


# --- Access control / abuse protection ----------------------------------------------------
class UnauthorizedError(VoiceAgentError):
    """Missing or wrong API token (only when ``API_AUTH_TOKEN`` is configured)."""

    status_code = 401
    code = "unauthorized"


class RateLimitedError(VoiceAgentError):
    """This client sent too many expensive requests; protects provider credits."""

    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RequestTooLargeError(VoiceAgentError):
    status_code = 413
    code = "request_too_large"


# --- External providers -------------------------------------------------------------------
class ProviderError(VoiceAgentError):
    """An external provider (Sonex, LLM) failed or returned something unexpected."""

    status_code = 502
    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        upstream_status: int | None = None,
        upstream_code: str | None = None,
        upstream_message: str | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.upstream_status = upstream_status
        self.upstream_code = upstream_code
        self.upstream_message = upstream_message
        self.request_id = request_id
        self.retry_after = retry_after


class ProviderAuthError(ProviderError):
    """The provider rejected our credentials (a server-side misconfiguration)."""

    status_code = 502
    code = "provider_auth_failed"


class ProviderQuotaError(ProviderError):
    """The provider account has insufficient balance or quota."""

    status_code = 503
    code = "provider_quota_exceeded"


class ProviderRateLimitError(ProviderError):
    """The provider rate limit was still exceeded after retrying."""

    status_code = 429
    code = "provider_rate_limited"


class ProviderUnavailableError(ProviderError):
    """The provider timed out, was unreachable or returned 5xx after retrying."""

    status_code = 503
    code = "provider_unavailable"


class ProviderRequestError(ProviderError):
    """The provider rejected the request as invalid (non-retryable 4xx)."""

    status_code = 502
    code = "provider_rejected_request"


class SynthesisRejectedError(ProviderError):
    """The TTS provider rejected the input (e.g. Pāṇini 422: empty or over-long text)."""

    status_code = 422
    code = "synthesis_rejected"
