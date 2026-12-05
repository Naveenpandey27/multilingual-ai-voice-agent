"""Streamlit frontend for the Multilingual AI Voice Agent.

Run (with the backend already running on port 8000)::

    streamlit run frontend/streamlit_app.py

All AI processing happens in the FastAPI backend; this file only renders the UI and
calls the API through :mod:`backend`. It never reads ``.env`` or any provider key.
"""

from __future__ import annotations

import base64
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `streamlit run` from anywhere

import theme  # noqa: E402
from backend import BackendClient, BackendError  # noqa: E402

client = BackendClient()

LANGUAGE_OPTIONS = {"auto": "Auto", "en": "English", "hi": "हिंदी", "hinglish": "Hinglish"}
UPLOAD_TYPES = ["wav", "mp3", "flac", "ogg", "opus", "webm", "aac", "m4a"]
STAGES = (("transcription", "Speech recognition"), ("llm", "LLM response"), ("tts", "Speech synthesis"))


# --- Cached backend reads -----------------------------------------------------------------
@st.cache_data(ttl=15, show_spinner=False)
def fetch_health() -> dict[str, Any] | None:
    try:
        return client.health()
    except BackendError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_voices() -> list[dict[str, Any]]:
    try:
        return client.voices()
    except BackendError:
        return []


@st.cache_data(ttl=5, show_spinner=False)
def fetch_conversations() -> list[dict[str, Any]]:
    try:
        return client.conversations()
    except BackendError:
        return []


@st.cache_data(ttl=900, show_spinner=False, max_entries=200)
def fetch_audio(audio_id: str) -> bytes | None:
    try:
        return client.audio(audio_id)
    except BackendError:
        return None


# --- State --------------------------------------------------------------------------------
def init_state() -> None:
    defaults: dict[str, Any] = {
        "conversation_id": uuid.uuid4().hex,
        "messages": [],
        "audio_cache": {},  # audio_id -> (bytes, content_type) for this browser session
        "autoplay_id": None,
        "language": "auto",
        "voice_id": None,
        "speed": 1.0,
        "autoplay": True,
        "show_panel": True,
        "error": None,
        "input_key": 0,  # bumped after each submission to reset the recorder/uploader
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def new_conversation() -> None:
    st.session_state.conversation_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.error = None
    st.session_state.autoplay_id = None
    fetch_conversations.clear()


def set_error(exc: BackendError) -> None:
    st.session_state.error = {
        "message": exc.friendly,
        "detail": exc.message if exc.message != exc.friendly else None,
        "code": exc.code,
        "request_id": exc.request_id,
    }


def time_label(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%H:%M")
    except ValueError:
        return ""


def turn_options() -> dict[str, Any]:
    return {
        "language": st.session_state.language,
        "voice_id": st.session_state.voice_id,
        "speed": st.session_state.speed if st.session_state.speed != 1.0 else None,
        # Audio is embedded in the reply and cached in this browser session, so playback
        # does not depend on the backend's temporary files (gone after a restart).
        "include_audio_base64": True,
    }


# --- Converting backend data into chat messages -------------------------------------------
def messages_from_turn(result: dict[str, Any], source: str) -> list[dict[str, Any]]:
    meta = result["metadata"]
    created = meta["created_at"]
    user = {
        "role": "user",
        "content": result["transcript"],
        "language": result["language"].get("utterance"),
        "created_at": created,
        "source": source,
    }
    audio = result.get("audio")
    if audio and audio.get("base64") and audio.get("audio_id"):
        st.session_state.audio_cache[audio["audio_id"]] = (base64.b64decode(audio["base64"]), audio["content_type"])
    assistant = {
        "role": "assistant",
        "content": result.get("reply_text"),
        "language": result["language"].get("reply"),
        "created_at": created,
        "status": result["status"],
        "errors": result.get("errors", []),
        "request_id": result["request_id"],
        "transcript": result["transcript"],
        "audio_id": audio.get("audio_id") if audio else None,
        "audio_type": audio.get("content_type") if audio else None,
        "voice": (audio or {}).get("voice", {}).get("name"),
        "accent_note": (audio or {}).get("voice", {}).get("accent_note"),
        "stages_ms": {k: v.get("latency_ms") for k, v in meta["stages"].items()},
        "total_ms": meta.get("total_ms"),
        "web_search": (meta.get("providers") or {}).get("llm_route") == "web_search",
        "metadata": meta,
    }
    return [user, assistant]


def messages_from_history(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages = []
    for turn in turns:
        meta = turn.get("metadata") or {}
        message: dict[str, Any] = {
            "role": turn["role"],
            "content": turn["content"],
            "language": turn.get("language"),
            "created_at": turn.get("created_at"),
            "request_id": turn.get("request_id"),
        }
        if turn["role"] == "user":
            message["source"] = meta.get("input", "voice")
        else:
            audio = meta.get("audio") or {}
            pipeline = meta.get("pipeline") or {}
            message |= {
                "status": pipeline.get("status", "completed"),
                "errors": [],
                "audio_id": audio.get("audio_id"),
                "audio_type": audio.get("content_type"),
                "stages_ms": pipeline.get("stages_ms", {}),
                "total_ms": pipeline.get("total_ms"),
                "web_search": (meta.get("llm") or {}).get("route") == "web_search",
                "metadata": {"usage": {"llm_total_tokens": (meta.get("llm") or {}).get("usage", {}).get("total_tokens")}},
            }
        messages.append(message)
    return messages


def load_conversation(conversation_id: str) -> None:
    try:
        detail = client.conversation(conversation_id)
    except BackendError as exc:
        set_error(exc)
        return
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = messages_from_history(detail["turns"])
    st.session_state.language = detail.get("preferred_language") or "auto"
    st.session_state.error = None
    st.session_state.autoplay_id = None


# --- Actions ------------------------------------------------------------------------------
def run_turn(kind: str, payload: Any, *, keep_input_on_error: bool = False) -> bool:
    """Send one turn to the backend and append the result. Returns whether it worked.

    The recorder is reset even on failure: it submits by itself, so keeping the clip
    would re-send it on every rerun. An uploaded file is only sent by its button, so it
    is kept after a failure (``keep_input_on_error``) for the user to see and retry.
    """
    st.session_state.error = None
    if not keep_input_on_error:
        st.session_state.input_key += 1
    label = "Transcribing, thinking and speaking…" if kind == "voice" else "Thinking and speaking…"
    with st.status(label, expanded=False) as status:
        st.caption(
            "Upload-and-wait: your audio is processed in one request "
            "(Valmiki → language model → Pāṇini), so the reply appears when every stage is done."
        )
        try:
            if kind == "voice":
                data, name, mime = payload
                result = client.voice_turn(
                    data, name, mime, conversation_id=st.session_state.conversation_id, options=turn_options()
                )
            else:
                result = client.chat(payload, conversation_id=st.session_state.conversation_id, options=turn_options())
        except BackendError as exc:
            set_error(exc)
            status.update(label="Couldn't process that", state="error")
            return False
        total = (result["metadata"].get("total_ms") or 0) / 1000
        status.update(label=f"Done in {total:.1f} s", state="complete")
    st.session_state.messages.extend(messages_from_turn(result, kind))
    if result.get("audio") and st.session_state.autoplay:
        st.session_state.autoplay_id = result["audio"]["audio_id"]
    fetch_conversations.clear()
    if keep_input_on_error:
        st.session_state.input_key += 1  # sent successfully: clear the uploader
    return True


def retry_reply(index: int) -> None:
    """Re-ask the LLM using the stored transcript (no second transcription)."""
    failed = st.session_state.messages[index]
    try:
        result = client.chat(failed["transcript"], conversation_id=st.session_state.conversation_id, options=turn_options())
    except BackendError as exc:
        set_error(exc)
        return
    st.session_state.messages[index] = messages_from_turn(result, "text")[1]
    if result.get("audio") and st.session_state.autoplay:
        st.session_state.autoplay_id = result["audio"]["audio_id"]


def generate_audio(index: int) -> None:
    """Retry speech synthesis for a reply whose audio failed."""
    message = st.session_state.messages[index]
    try:
        result = client.speak(
            message["content"], language=message.get("language"), voice_id=st.session_state.voice_id, speed=st.session_state.speed
        )
    except BackendError as exc:
        set_error(exc)
        return
    st.session_state.audio_cache[result["audio_id"]] = (base64.b64decode(result["audio_base64"]), result["content_type"])
    message |= {"audio_id": result["audio_id"], "audio_type": result["content_type"], "status": "completed", "errors": []}
    st.session_state.autoplay_id = result["audio_id"]


def replay(audio_id: str) -> None:
    st.session_state.autoplay_id = audio_id


def clear_conversation() -> None:
    try:
        client.clear_conversation(st.session_state.conversation_id)
    except BackendError as exc:
        if exc.code != "conversation_not_found":
            set_error(exc)
            return
    st.session_state.messages = []
    st.session_state.autoplay_id = None
    fetch_conversations.clear()


# --- Sidebar ------------------------------------------------------------------------------
def voice_label(voice: dict[str, Any]) -> str:
    parts = [voice["name"], voice.get("native_language"), voice.get("gender")]
    return " · ".join(p for p in parts if p)


def render_sidebar(health: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.html(theme.brand())
        st.button("＋  New conversation", type="primary", width="stretch", on_click=new_conversation)

        st.html('<div class="side-label">Conversations</div>')
        conversations = fetch_conversations()
        if not conversations:
            st.caption("Your conversations will appear here.")
        for conv in conversations[:12]:
            current = conv["conversation_id"] == st.session_state.conversation_id
            title = conv.get("title") or "New conversation"
            title = title if len(title) <= 30 else title[:29].rstrip() + "…"
            st.button(
                f"💬  {title}",
                key=f"conv_{conv['conversation_id']}",
                width="stretch",
                type="tertiary",
                disabled=current,
                help=f"{conv['turn_count'] // 2} exchanges · last active {time_label(conv['updated_at'])}",
                on_click=load_conversation,
                args=(conv["conversation_id"],),
            )

        st.html('<div class="side-label">Reply language</div>')
        choice = st.segmented_control(
            "Reply language",
            options=list(LANGUAGE_OPTIONS),
            format_func=LANGUAGE_OPTIONS.get,
            default=st.session_state.language,
            label_visibility="collapsed",
            help="Auto answers in the language you speak. Choosing one keeps replies in it.",
        )
        st.session_state.language = choice or "auto"

        st.html('<div class="side-label">Voice</div>')
        voices = fetch_voices()
        language = st.session_state.language
        if language != "auto":
            voices = [v for v in voices if language in (v.get("native_for") or [])] or voices
        options = {"Automatic — native voice per language": None} | {voice_label(v): v["id"] for v in voices}
        current_label = next((k for k, v in options.items() if v == st.session_state.voice_id), None)
        label = st.selectbox(
            "Voice",
            list(options),
            index=list(options).index(current_label) if current_label else 0,
            label_visibility="collapsed",
            help="Any voice can read all three languages, but with its own accent.",
        )
        st.session_state.voice_id = options[label]

        with st.expander("⚙️  Settings"):
            st.session_state.autoplay = st.toggle("Auto-play replies", value=st.session_state.autoplay)
            st.session_state.show_panel = st.toggle("Show experiment panel", value=st.session_state.show_panel)
            st.session_state.speed = st.slider("Speech speed", 0.75, 1.5, st.session_state.speed, 0.05)
            st.caption(f"Backend: `{client.base_url}`")
            st.caption(f"Conversation: `{st.session_state.conversation_id[:12]}`")

        if health:
            st.html('<div class="side-label">Services</div>' + theme.service_status(health["services"]))


# --- Main area ----------------------------------------------------------------------------
def render_error() -> None:
    error = st.session_state.error
    if not error:
        return
    lines = [error["message"]]
    if error.get("detail"):
        lines.append(f"Details: {error['detail']}")
    lines.append(f"code `{error['code']}`" + (f" · request `{error['request_id']}`" if error.get("request_id") else ""))
    st.error("\n\n".join(lines), icon="⚠️")


def audio_for(message: dict[str, Any]) -> tuple[bytes, str] | None:
    audio_id = message.get("audio_id")
    if not audio_id:
        return None
    if audio_id in st.session_state.audio_cache:
        return st.session_state.audio_cache[audio_id]
    data = fetch_audio(audio_id)
    return (data, message.get("audio_type") or "audio/mpeg") if data else None


def render_assistant(index: int, message: dict[str, Any]) -> None:
    if message["status"] == "failed":
        error = (message.get("errors") or [{}])[0]
        st.markdown("**I heard you, but couldn't generate a reply.**")
        st.caption(error.get("message", "The language model is unavailable."))
        st.button("↻ Retry reply", key=f"retry_{index}", on_click=retry_reply, args=(index,))
        st.html(theme.meta_line(theme.badge("Reply failed", "err"), time_label(message.get("created_at"))))
        return

    st.markdown(message["content"])
    audio = audio_for(message)
    parts = [theme.language_badge(message.get("language"))]
    if message.get("web_search"):
        parts.append(theme.badge("🌐 Web search", "web"))
    if message.get("voice"):
        parts.append(theme.badge(f"🔊 {message['voice']}", "voice"))
    if audio:
        data, mime = audio
        st.audio(data, format=mime, autoplay=message["audio_id"] == st.session_state.autoplay_id)
    elif message.get("audio_id"):
        parts.append(theme.badge("Audio expired", "warn"))
    elif message["status"] == "partial":
        error = (message.get("errors") or [{}])[0]
        parts.append(theme.badge("Audio unavailable", "warn"))
        st.caption(f"🔇 {error.get('message', 'Speech synthesis failed.')}")
        st.button("🔊 Generate audio", key=f"tts_{index}", on_click=generate_audio, args=(index,))
    if message.get("total_ms"):
        parts.append(f"<span>⏱ {message['total_ms'] / 1000:.1f} s</span>")
    parts.append(f"<span>{time_label(message.get('created_at'))}</span>")
    st.html(theme.meta_line(*parts))
    if audio:
        st.button("↻ Replay", key=f"replay_{index}", type="tertiary", on_click=replay, args=(message["audio_id"],))
    if message.get("accent_note"):
        st.caption(f"ℹ️ {message['accent_note']}")


def render_messages() -> None:
    for index, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            with st.chat_message("user", avatar="🧑"):
                st.markdown(message["content"])
                st.html(
                    theme.meta_line(
                        theme.language_badge(message.get("language")),
                        f"<span>{'🎙️ spoken' if message.get('source') == 'voice' else '⌨️ typed'}</span>",
                        f"<span>{time_label(message.get('created_at'))}</span>",
                    )
                )
        else:
            with st.chat_message("assistant", avatar="✨"):
                render_assistant(index, message)
    st.session_state.autoplay_id = None  # play each reply automatically only once


def stage_text(message: dict[str, Any], key: str, unit: str = " ms") -> str:
    """Latency of a stage, or why there is none (skipped / failed)."""
    stage = ((message.get("metadata") or {}).get("stages") or {}).get(key) or {}
    if stage.get("status") == "error":
        return "failed"
    value = message["stages_ms"].get(key)
    if value is None or stage.get("status") == "skipped":
        return "—"
    return f"{value:,.0f}{unit}"


def render_experiment_panel() -> None:
    replies = [m for m in st.session_state.messages if m["role"] == "assistant" and m.get("stages_ms")]
    if not replies or not st.session_state.show_panel:
        return
    with st.expander("📊  Experiment panel — pipeline metrics", expanded=False):
        last = replies[-1]
        cols = st.columns(5)
        for col, (key, label) in zip(cols, STAGES, strict=False):
            col.metric(label, stage_text(last, key))
        cols[3].metric("Total response", f"{last['total_ms']:,.0f} ms" if last.get("total_ms") else "—")
        language = (last.get("metadata") or {}).get("language") or {}
        cols[4].metric("Detected language", theme.LANGUAGE_LABELS.get(language.get("utterance") or "", "—"))
        st.caption(
            "Measured by the backend for the latest turn. Stages run one after another "
            "(upload-and-wait, not streaming). Typed messages skip speech recognition."
        )
        def ms(value: float | None) -> str:
            return f"{value:,.0f}" if value is not None else "—"

        rows = []
        for n, m in enumerate(replies, 1):
            meta = m.get("metadata") or {}
            rows.append(
                {
                    "#": n,
                    "time": time_label(m.get("created_at")),
                    "status": m.get("status"),
                    "heard": (meta.get("language") or {}).get("utterance") or "—",
                    "replied": m.get("language") or "—",
                    "stt ms": stage_text(m, "transcription", ""),
                    "llm ms": stage_text(m, "llm", ""),
                    "tts ms": stage_text(m, "tts", ""),
                    "total ms": ms(m.get("total_ms")),
                    "tokens": str((meta.get("usage") or {}).get("llm_total_tokens") or "—"),
                    "audio s": str(meta.get("output_audio_seconds") or "—"),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")


def render_composer() -> None:
    key = st.session_state.input_key
    # A keyed control (not st.tabs) so the chosen mode survives reruns, for example
    # when an error message appears and shifts the page.
    mode = st.segmented_control(
        "Input", ["🎙️ Record", "📁 Upload audio"], key="input_mode", label_visibility="collapsed"
    ) or "🎙️ Record"
    if mode == "🎙️ Record":
        recording = st.audio_input("Tap the microphone, speak, then tap again to send", key=f"rec_{key}")
        if recording is not None:
            run_turn("voice", (recording.getvalue(), recording.name or "recording.wav", recording.type or "audio/wav"))
            st.rerun()
    else:
        uploaded = st.file_uploader(
            "WAV, MP3, FLAC, OGG, WebM, AAC or M4A · max 10 MB", type=UPLOAD_TYPES, key=f"up_{key}"
        )
        if uploaded is not None and st.button("Send audio", type="primary"):
            run_turn(
                "voice",
                (uploaded.getvalue(), uploaded.name, uploaded.type or "application/octet-stream"),
                keep_input_on_error=True,
            )
            st.rerun()
    # Right under the input that caused it, so it cannot be missed.
    render_error()
    if text := st.chat_input("…or type a message"):
        run_turn("text", text)
        st.rerun()


def assistant_page() -> None:
    health = fetch_health()
    render_sidebar(health)
    if health is None:
        st.html(theme.hero())
        st.error(
            f"Can't reach the backend at `{client.base_url}`. Start it with "
            "`uvicorn app.main:app --port 8000`, then refresh this page.",
            icon="🔌",
        )
        return

    if st.session_state.messages:
        title_col, action_col = st.columns([5, 1], vertical_alignment="center")
        title = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "Conversation")
        title_col.markdown(f"#### {title[:60]}")
        action_col.button("🗑 Clear", on_click=clear_conversation, width="stretch", help="Clear this conversation's history")
        render_messages()
        render_experiment_panel()
    else:
        st.html(theme.hero())
    render_composer()


# --- Speech lab (developer tools) ---------------------------------------------------------
def lab_page() -> None:
    render_sidebar(fetch_health())
    st.markdown("### 🧪 Speech lab")
    st.caption("Test each Sonex service on its own. Every action here uses your Sonex credits.")
    stt_tab, tts_tab = st.tabs(["Speech-to-text (Valmiki)", "Text-to-speech (Pāṇini)"])
    with stt_tab:
        uploaded = st.file_uploader("Audio file", type=UPLOAD_TYPES, key="lab_file")
        if uploaded and st.button("Transcribe", type="primary"):
            with st.spinner("Transcribing…"):
                try:
                    result = client.transcribe(uploaded.getvalue(), uploaded.name, uploaded.type or "application/octet-stream")
                except BackendError as exc:
                    st.error(exc.friendly)
                    return
            st.text_area("Transcript", result["text"] or "(no speech detected)", disabled=True)
            cols = st.columns(3)
            cols[0].metric("Detected language", theme.LANGUAGE_LABELS.get(result["language"]["code"], "—"))
            cols[1].metric("Valmiki latency", f"{result['latency']['api_ms']:,.0f} ms")
            cols[2].metric("Audio", f"{result['duration_seconds']:.1f} s")
            with st.expander("Full response"):
                st.json(result)
    with tts_tab:
        text = st.text_area("Text to speak", placeholder="नमस्ते! Aaj aapki meeting 10:30 baje hai.", max_chars=5000)
        if text.strip() and st.button("Speak", type="primary"):
            with st.spinner("Generating speech…"):
                try:
                    result = client.speak(text, language=st.session_state.language, voice_id=st.session_state.voice_id, speed=st.session_state.speed)
                except BackendError as exc:
                    st.error(exc.friendly)
                    return
            st.audio(base64.b64decode(result["audio_base64"]), format=result["content_type"], autoplay=True)
            cols = st.columns(3)
            cols[0].metric("Language", theme.LANGUAGE_LABELS.get(result["language"]["code"], "—"))
            cols[1].metric("Voice", result["voice"].get("name") or "default")
            cols[2].metric("Pāṇini latency", f"{result['latency']['api_ms']:,.0f} ms")
            if result["voice"].get("accent_note"):
                st.info(result["voice"]["accent_note"])


def main() -> None:
    st.set_page_config(page_title="Multilingual AI Voice Agent", page_icon="🎙️", layout="centered")
    st.html(theme.CSS)
    init_state()
    page = st.navigation(
        [st.Page(assistant_page, title="Assistant", icon="💬", default=True), st.Page(lab_page, title="Speech lab", icon="🧪")],
        position="top",
    )
    page.run()


main()
