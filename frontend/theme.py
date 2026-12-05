"""Visual theme: CSS and small HTML snippets for the Streamlit app.

Base colors live in ``.streamlit/config.toml``; this adds layout polish (cards, chat
bubbles, badges, subtle motion). All HTML built here escapes user-provided text.
"""

from __future__ import annotations

import html

LANGUAGE_LABELS = {"hi": "Hindi", "en": "English", "hinglish": "Hinglish", "unknown": "Unknown"}

CSS = """
<style>
:root {
  --bg: #0A0B10; --surface: #11131A; --surface-2: #171A23; --border: rgba(255,255,255,0.07);
  --text: #E7E9EE; --muted: #9AA0AE; --accent: #8B5CF6; --accent-2: #22D3EE;
  --ok: #34D399; --warn: #FBBF24; --err: #F87171;
}
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; }
[data-testid="stHeader"] { background: rgba(10,11,16,.86); backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border); }
.block-container { padding-top: 4.4rem; padding-bottom: 7rem; max-width: 920px; }
h1, h2, h3 { letter-spacing: -0.02em; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stBaseButton-tertiary"]) {
  margin-bottom: -.6rem; }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] { width: 100%; justify-content: flex-start;
  padding: .4rem .6rem; border-radius: 9px; }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div { justify-content: flex-start; width: 100%; min-width: 0; }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] span { min-width: 0; }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p { text-align: left; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; color: var(--muted); }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover { background: var(--surface-2); }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover p { color: var(--text); }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:disabled { background: rgba(139,92,246,.14);
  opacity: 1; }
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:disabled p { color: var(--text); }
.brand { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1.1rem; }
.brand-logo { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--accent), var(--accent-2)); font-size: 1.2rem;
  box-shadow: 0 6px 22px rgba(139,92,246,.35); }
.brand-name { font-weight: 700; font-size: 1.02rem; line-height: 1.15; }
.brand-sub { color: var(--muted); font-size: .74rem; }
.side-label { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em;
  margin: 1.1rem 0 .35rem; }
.status-row { display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .2rem; }
.status-dot { font-size: .72rem; padding: .15rem .5rem; border-radius: 999px; border: 1px solid var(--border);
  color: var(--muted); }
.status-dot.on::before { content: "●"; color: var(--ok); margin-right: .3rem; }
.status-dot.off::before { content: "●"; color: var(--err); margin-right: .3rem; }

/* Hero / empty state */
.hero { text-align: center; padding: 2.2rem 1rem 1.2rem; animation: fadeUp .5s ease both; }
.hero-orb { width: 74px; height: 74px; margin: 0 auto 1.1rem; border-radius: 50%;
  background: radial-gradient(circle at 30% 30%, #C4B5FD, var(--accent) 45%, #0E7490 100%);
  box-shadow: 0 0 0 10px rgba(139,92,246,.08), 0 0 60px rgba(34,211,238,.25);
  animation: pulse 3.2s ease-in-out infinite; }
.hero h1 { font-size: 2.1rem; margin: 0 0 .5rem;
  background: linear-gradient(90deg, #fff, #C4B5FD 55%, var(--accent-2));
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: var(--muted); max-width: 560px; margin: 0 auto; font-size: 1rem; }
.features { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem; margin: 1.6rem 0 .6rem; }
.feature { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 1rem;
  text-align: left; transition: border-color .2s, transform .2s; }
.feature:hover { border-color: rgba(139,92,246,.45); transform: translateY(-2px); }
.feature b { display: block; margin: .35rem 0 .2rem; font-size: .92rem; }
.feature span { color: var(--muted); font-size: .82rem; }
.try { color: var(--muted); font-size: .82rem; text-align: center; margin-top: .9rem; }
.try code { background: var(--surface-2); color: #C4B5FD; border-radius: 6px; padding: .1rem .4rem; }
@media (max-width: 720px) { .features { grid-template-columns: 1fr; } .hero h1 { font-size: 1.6rem; } }

/* Chat */
[data-testid="stChatMessage"] { background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: .85rem 1rem; margin-bottom: .7rem; animation: fadeUp .35s ease both; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) {
  background: linear-gradient(180deg, rgba(139,92,246,.13), rgba(139,92,246,.06));
  border-color: rgba(139,92,246,.25); max-width: 88%; margin-left: auto; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from assistant"]) { max-width: 94%; }
@media (max-width: 720px) {
  [data-testid="stChatMessage"] { max-width: 100% !important; }
}
.meta { display: flex; align-items: center; flex-wrap: wrap; gap: .45rem; color: var(--muted);
  font-size: .74rem; margin-top: .45rem; }
.badge { padding: .08rem .5rem; border-radius: 999px; font-size: .7rem; font-weight: 600;
  border: 1px solid var(--border); }
.badge.hi { color: #FCD34D; background: rgba(251,191,36,.1); border-color: rgba(251,191,36,.25); }
.badge.en { color: #7DD3FC; background: rgba(56,189,248,.1); border-color: rgba(56,189,248,.25); }
.badge.hinglish { color: #C4B5FD; background: rgba(139,92,246,.12); border-color: rgba(139,92,246,.3); }
.badge.unknown { color: var(--muted); }
.badge.voice { color: #6EE7B7; background: rgba(52,211,153,.08); border-color: rgba(52,211,153,.22); }
.badge.web { color: #93C5FD; background: rgba(96,165,250,.08); border-color: rgba(96,165,250,.25); }
.badge.warn { color: var(--warn); background: rgba(251,191,36,.08); border-color: rgba(251,191,36,.25); }
.badge.err { color: var(--err); background: rgba(248,113,113,.08); border-color: rgba(248,113,113,.25); }
.label { color: var(--muted); font-size: .7rem; text-transform: uppercase; letter-spacing: .07em; margin-bottom: .15rem; }

/* Composer */
.composer-title { color: var(--muted); font-size: .8rem; margin: .6rem 0 .3rem; }
[data-testid="stAudioInput"], [data-testid="stFileUploader"] section {
  border-radius: 14px !important; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: var(--border); background: var(--surface); }
[data-testid="stMetric"] { background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px;
  padding: .6rem .8rem; }
[data-testid="stMetricLabel"] { color: var(--muted); }
.stButton button { border-radius: 10px; transition: transform .12s, border-color .2s; }
.stButton button:hover { transform: translateY(-1px); }

@keyframes fadeUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 10px rgba(139,92,246,.08), 0 0 50px rgba(34,211,238,.18); }
  50% { box-shadow: 0 0 0 16px rgba(139,92,246,.05), 0 0 80px rgba(34,211,238,.3); } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def brand() -> str:
    return (
        '<div class="brand"><div class="brand-logo">🎙️</div><div>'
        '<div class="brand-name">Voice Agent</div>'
        '<div class="brand-sub">Multilingual · powered by Sonex Labs</div></div></div>'
    )


def hero() -> str:
    features = [
        ("🗣️", "Speak naturally", "Hindi, English or Hinglish, even mixed in one sentence."),
        ("🧠", "Remembers context", "Ask follow-ups. It keeps the conversation in mind."),
        ("🔊", "Answers out loud", "Replies are spoken back in a matching native voice."),
    ]
    cards = "".join(
        f'<div class="feature">{icon}<b>{esc(title)}</b><span>{esc(body)}</span></div>'
        for icon, title, body in features
    )
    return (
        '<div class="hero"><div class="hero-orb"></div>'
        "<h1>Talk to your multilingual assistant</h1>"
        "<p>Record or upload a question. It's transcribed by Sonex Valmiki, answered by the "
        "language model, and spoken back with Sonex Pāṇini.</p>"
        f'<div class="features">{cards}</div>'
        '<div class="try">Try: <code>Interview ke liye 3 tips do</code> · '
        "<code>मुझे एक छोटी कहानी सुनाओ</code> · <code>What can you help me with?</code></div></div>"
    )


def language_badge(code: str | None) -> str:
    code = code or "unknown"
    return f'<span class="badge {esc(code)}">{esc(LANGUAGE_LABELS.get(code, code))}</span>'


def badge(text: str, kind: str = "") -> str:
    return f'<span class="badge {esc(kind)}">{esc(text)}</span>'


def meta_line(*parts: str) -> str:
    return f'<div class="meta">{"".join(p for p in parts if p)}</div>'


def service_status(services: dict[str, str | None]) -> str:
    labels = {"stt": "Valmiki STT", "llm": "LLM", "tts": "Pāṇini TTS", "web_search": "Web search"}
    dots = "".join(
        f'<span class="status-dot {"on" if services.get(k) else "off"}">{esc(v)}</span>' for k, v in labels.items()
    )
    return f'<div class="status-row">{dots}</div>'
