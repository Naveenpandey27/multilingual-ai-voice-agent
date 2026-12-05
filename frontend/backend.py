"""HTTP client for the FastAPI backend.

The frontend never talks to Sonex or the LLM and never sees provider keys: every
action is an API call to the backend. Configuration comes from environment variables
of the Streamlit process, or from Streamlit secrets (``.streamlit/secrets.toml`` or the
secrets box of Streamlit Community Cloud); environment variables win:

* ``BACKEND_URL``        default ``http://localhost:8000``
* ``BACKEND_API_TOKEN``  only if the backend sets ``API_AUTH_TOKEN``; it is used
  server-side by Streamlit and never sent to the browser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

FRIENDLY_ERRORS: dict[str, str] = {
    "no_speech_detected": "I couldn't hear any speech in that recording. Try speaking a little closer to the microphone.",
    "invalid_audio": (
        "Sonex couldn't read that audio. If the file plays fine on your device, convert it to "
        "WAV or MP3 and try again; if it was a recording, record it again."
    ),
    "audio_too_large": "That recording is too long or too large. The limit is 10 MB or 10 minutes.",
    "unsupported_audio_format": "That file type isn't supported. Use WAV, MP3, FLAC, OGG, WebM, AAC or M4A.",
    "request_too_large": "That upload is too large. The limit is 10 MB.",
    "rate_limited": "You're sending requests very quickly. Please wait a moment and try again.",
    "provider_rate_limited": "The speech service is busy right now. Please try again in a few seconds.",
    "provider_unavailable": "A speech or language service is temporarily unavailable. Please try again.",
    "provider_quota_exceeded": "The Sonex Labs account has run out of credits for this service.",
    "provider_auth_failed": "The backend's Sonex Labs API key was rejected. Check the server configuration.",
    "service_not_configured": "This feature isn't configured on the backend (missing API key).",
    "unauthorized": "The backend requires an API token. Set BACKEND_API_TOKEN for the frontend.",
    "conversation_not_found": "That conversation no longer exists. It may have expired.",
    "audio_not_found": "This audio has expired. Replies are kept for 15 minutes.",
    "client_closed_request": "The request was cancelled.",
}


class BackendError(Exception):
    """A user-presentable error from the backend (or from reaching it)."""

    def __init__(self, message: str, *, code: str = "error", request_id: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.request_id = request_id
        self.status = status

    @property
    def friendly(self) -> str:
        return FRIENDLY_ERRORS.get(self.code, self.message)


def setting(name: str, default: str | None = None) -> str | None:
    """``name`` from the environment, else from Streamlit secrets, else ``default``."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file, or not running under Streamlit
        value = None
    return str(value) if value else default


@dataclass
class BackendClient:
    base_url: str = field(default_factory=lambda: (setting("BACKEND_URL") or "http://localhost:8000").rstrip("/"))
    token: str | None = field(default_factory=lambda: setting("BACKEND_API_TOKEN"))
    timeout: float = field(default_factory=lambda: float(setting("FRONTEND_REQUEST_TIMEOUT") or "120"))
    transport: httpx.BaseTransport | None = None  # tests only

    def _client(self) -> httpx.Client:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        return httpx.Client(base_url=self.base_url, timeout=self.timeout, headers=headers, transport=self.transport)

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            with self._client() as client:
                response = client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise BackendError("The backend took too long to answer.", code="timeout") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"Can't reach the backend at {self.base_url}.", code="unreachable") from exc
        if response.is_success:
            return response
        try:
            error = response.json()["error"]
            raise BackendError(
                error.get("message", "Request failed."),
                code=error.get("code", "error"),
                request_id=error.get("request_id"),
                status=response.status_code,
            )
        except (ValueError, KeyError, TypeError):
            raise BackendError(f"Backend returned HTTP {response.status_code}.", status=response.status_code) from None

    # --- System ---------------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self.request("GET", "/health").json()

    def voices(self, language: str | None = None) -> list[dict[str, Any]]:
        params = {"language": language} if language and language != "auto" else None
        return self.request("GET", "/api/v1/tts/voices", params=params).json()

    # --- Conversations --------------------------------------------------------------------
    def conversations(self, limit: int = 30) -> list[dict[str, Any]]:
        return self.request("GET", "/api/v1/conversations", params={"limit": limit}).json()

    def conversation(self, conversation_id: str) -> dict[str, Any]:
        return self.request("GET", f"/api/v1/conversations/{conversation_id}").json()

    def create_conversation(self, language: str | None = None) -> dict[str, Any]:
        body = {"language": language} if language else {}
        return self.request("POST", "/api/v1/conversations", json=body).json()

    def set_language(self, conversation_id: str, language: str) -> dict[str, Any]:
        return self.request("PATCH", f"/api/v1/conversations/{conversation_id}", json={"language": language}).json()

    def clear_conversation(self, conversation_id: str) -> dict[str, Any]:
        return self.request("DELETE", f"/api/v1/conversations/{conversation_id}/turns").json()

    def delete_conversation(self, conversation_id: str) -> None:
        self.request("DELETE", f"/api/v1/conversations/{conversation_id}")

    # --- Turns ----------------------------------------------------------------------------
    def voice_turn(
        self, audio: bytes, filename: str, mime: str, *, conversation_id: str, options: dict[str, Any]
    ) -> dict[str, Any]:
        form = {"conversation_id": conversation_id, "include_audio_base64": "true"}
        form |= {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in options.items() if v is not None}
        return self.request("POST", "/api/v1/voice-turn", files={"file": (filename, audio, mime)}, data=form).json()

    def chat(self, text: str, *, conversation_id: str, options: dict[str, Any]) -> dict[str, Any]:
        body = {"text": text, "conversation_id": conversation_id, "include_audio_base64": True}
        body |= {k: v for k, v in options.items() if v is not None}
        return self.request("POST", "/api/v1/chat", json=body).json()

    def speak(self, text: str, *, language: str | None, voice_id: str | None, speed: float | None) -> dict[str, Any]:
        body: dict[str, Any] = {"text": text, "include_audio_base64": True, "language": language or "auto"}
        if voice_id:
            body["voice_id"] = voice_id
        if speed:
            body["speed"] = speed
        return self.request("POST", "/api/v1/tts", json=body).json()

    def audio(self, audio_id: str) -> bytes:
        return self.request("GET", f"/api/v1/tts/audio/{audio_id}").content

    # --- Labs -----------------------------------------------------------------------------
    def transcribe(self, audio: bytes, filename: str, mime: str) -> dict[str, Any]:
        return self.request("POST", "/api/v1/transcribe", files={"file": (filename, audio, mime)}).json()
