# Conversation engine and voice pipeline

This document explains how one turn (spoken or typed) becomes a reply, and how the
system keeps context and language consistent.

## Components

| Class | File | Responsibility |
|---|---|---|
| `VoiceAgent` | `app/pipeline/voice_agent.py` | Runs the stages in order (STT, conversation, TTS), times each one, builds `PipelineMetadata`, limits how many turns run at once |
| `ConversationManager` | `app/conversation/manager.py` | Runs one exchange: language decision, prompt, LLM call, formatting, saving the turns |
| `ConversationMemory` | `app/conversation/memory.py` | Conversations and turns: context window, retention, title |
| `ConversationStore` | `app/conversation/store.py` | Storage: in-memory (capped, least recently used dropped first) or SQLite |
| `LanguageManager` | `app/language/manager.py` | Chooses the reply language and script, and writes the language instruction |
| `LLMService` | `app/services/llm/service.py` | Wraps any `LLMProvider` with a total deadline; returns text, model, latency, finish reason, token usage |
| `ResponseFormatter` | `app/conversation/formatter.py` | Makes the reply speakable: removes markdown, code, URLs and emoji; turns lists into sentences; caps sentences and characters |
| `SpeechGenerator` | `app/speech/generator.py` | Pāṇini voice for each language, temporary audio files, TTS metadata |

The LLM provider is set in configuration (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL`,
`LLM_API_KEY`) and is independent of Sonex.

- `sonex` uses Vyas, the Sonex LLM.
- `openai_compatible` uses any OpenAI-style API.
- `mock` echoes the user's message offline.

## Web search (Groq)

When `GROQ_API_KEY` is set, `WebSearchRouter` (`app/services/llm/router.py`) sends
questions that need the internet to Groq's `openai/gpt-oss-20b` (or `-120b`). The
request uses the built-in `browser_search` tool (`tool_choice: "required"`,
`reasoning_effort: "low"`), as documented at https://console.groq.com/docs/browser-search.
Every other question stays on the main LLM (`LLM_PROVIDER`).

| How a question gets there | `route_reason` |
|---|---|
| It obviously needs live data: news, weather, prices, scores, "latest", "search…", and Hindi/Hinglish equivalents such as *khabar, mausam, keemat* or ताज़ा, ख़बर, मौसम, कीमत | `live_data_request` |
| The main model replies with the marker `[[WEB_SEARCH]]`, as its instructions tell it to when it lacks current or specific facts | `model_requested_search` |
| The main model says it has no information ("I don't have information about…", "जानकारी नहीं") | `model_lacked_information` |
| `WEB_SEARCH_MODE=always` | `always` |

Search answers are formatted like every other reply: one to three spoken sentences,
with URLs and citation marks (`【1†…】`, `[1]`) removed.

**Failure handling.** If Groq fails after the main model said it lacked the
information, that reply is used instead (`web_search_failed`). If the main model only
returned the marker, there is nothing usable to speak, so the turn fails with
"Web search is unavailable".

**Metadata.**
- `providers.llm_route` (`primary` or `web_search`) and `providers.llm_route_reason`
- `usage.llm_escalation_tokens`: tokens the main model spent before handing over
- The UI shows a 🌐 *Web search* badge on these answers.

**Cost.** An escalated question costs a short main-model call plus a Groq call, and the
reasoning and browsing tokens count. Groq's per-search price for `browser_search` was
not on its public pricing page when this was written; check your Groq console.

## Conversations and sessions

- Each conversation has an ID, made of `[A-Za-z0-9_-]{1,64}`. A turn without an ID
  starts a new conversation and returns its ID. A turn with an unknown ID creates that
  conversation.
- Each turn is stored with:
  - its role, text and language
  - a timestamp, `turn_id` and `request_id`
  - metadata: the reply's latency, status and audio details
- The title comes from the first user message. The language preference and any custom
  system prompt are stored per conversation.
- The history sent to the LLM is limited to the last `MAX_HISTORY_TURNS` turns **and**
  to `MAX_HISTORY_CHARS` characters, so the prompt size and cost stay bounded. It always
  starts with a user turn.
- Deleting history: `DELETE /conversations/{id}/turns` clears it, and
  `DELETE /conversations/{id}` removes the conversation. Conversations idle for more than
  `CONVERSATION_TTL_HOURS` are deleted automatically.

## Prompt

Messages sent to the LLM are, in this order:

1. The system prompt, from `config/system_prompt.txt`, or `SYSTEM_PROMPT`, or the
   conversation's own prompt. It asks for:
   - one to three spoken sentences, with no markdown, lists or emoji
   - using the history to understand follow-up questions
   - one clarifying question when the request is ambiguous
   - no invented facts and no claims of live data
2. The language instruction from `LanguageManager`: which language and script to use,
   no language switching unless the user switches, and names, numbers, dates and
   technical terms left exactly as the user wrote them.
3. The bounded history.
4. The new user message.

## Language rules

The reply language is decided in this order (`LanguageDecision.source` records which
rule applied):

1. **`explicit_request`**: the user asks in this message ("reply in English",
   "Hindi mein bolo", "हिंदी में बताओ", "switch to Hinglish").
2. **`preference`**: the language chosen for the conversation, from the UI or the API
   `language` field. `auto` clears it.
3. **`provider`**: a language reported by the STT provider. Valmiki does not report a
   language today. The hook exists so a future provider field is used directly.
4. **`detected`**: the share of Devanagari and Latin letters, plus a lexicon of
   romanized Hindi function words. Mixed scripts or romanized Hindi count as Hinglish.
5. **`conversation`**: an utterance of at most 2 words, or one that cannot be classified
   ("ok", "haan", "thanks"), keeps the language of the previous reply instead of
   switching.

Hinglish is never forced into pure Hindi or pure English:

- If the user writes in Roman script, the reply uses Roman script.
- If the user writes in mixed script, the reply uses Devanagari for Hindi words and Latin
  for English words.
- Valmiki sometimes writes Hinglish in Urdu (Perso-Arabic) script. Such a transcript is
  treated as Hindustani, the reply is in Devanagari, and the decision records a note.

## Pipeline stages

`POST /api/v1/voice-turn` runs these stages:

| # | Stage | On failure |
|---|---|---|
| 1 | Validate the audio (magic bytes, size, duration) | `4xx` error, nothing is called |
| 2 | Valmiki transcription. The original file is sent first; if Valmiki cannot read a compressed upload (MP3, M4A, OGG, WebM, AAC, FLAC), it is converted to 16 kHz mono WAV and sent once more (`providers.stt_converted_from` records it). Turn off with `STT_CONVERT_REJECTED_AUDIO=false`. | Error response: there is nothing to reply to |
| 3 | Language decision | (cannot fail) |
| 4 | LLM reply with history | `status: "failed"`. The **transcript is returned and saved** in the conversation; the UI shows "Retry reply" |
| 5 | Pāṇini speech | `status: "partial"`. The reply text is returned and saved; the UI shows "Generate audio" |

- `POST /api/v1/chat` runs stages 3–5 for typed text.
- An empty transcript is not sent to the LLM. The turn returns `422 no_speech_detected`,
  and the user is asked to speak again. Empty typed text returns `empty_message`.
- If the client disconnects, processing is cancelled, so no tokens or characters are
  spent on an answer nobody will receive.

### Metadata for each turn

Every turn produces one `PipelineMetadata`. The same object is returned in the response
and added to `PIPELINE_LOG_PATH` (JSON Lines, without text or audio). It contains:

- `request_id` (unique per turn, also in `X-Request-ID` and in every log line) and `conversation_id`
- `status`: `completed`, `partial` or `failed`
- `processing: "upload_and_wait"`
- `stages`: one entry each for validation, transcription, llm and tts. Each has `status`,
  `latency_ms` (our measured time, retries included), `provider_latency_ms` and `attempts`.
- `total_ms`, `input_audio_seconds`, `output_audio_seconds`, `transcript_chars`, `reply_chars`
- `language`: the utterance language, the reply language, the rule used, the script,
  whether the reply's language matches, and notes
- `usage`: STT seconds billed, LLM prompt, completion and total tokens, TTS characters billed
- `providers`: provider names, models, voice and request IDs from each provider
- `errors`: stage, code, message, provider, upstream status, and whether a retry may help

Latencies are measured with `time.perf_counter()` around each real call. Nothing is
estimated.

## Running it locally

See the [README](../README.md#12-running-locally). The quickest end-to-end check, which
spends no credits:

```powershell
$env:LLM_PROVIDER="mock"; $env:SONEX_API_KEY=""; uvicorn app.main:app
# in another terminal
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" `
     -d '{\"text\": \"Namaste, aaj ka plan kya hai?\", \"synthesize\": false}'
```

## Tests

| File | What it covers |
|---|---|
| `tests/test_conversation.py` | English, Hindi and Hinglish follow-ups; switching Hindi→English; context-dependent and ambiguous questions; empty transcription; history limits; formatter |
| `tests/test_language_manager.py` | Rule order, explicit requests, short utterances, Perso-Arabic transcripts, script instructions |
| `tests/test_pipeline.py` | Stage order, failure semantics, metadata, unique request IDs, logging without text |
| `tests/test_e2e_pipeline.py` | Integration through the real HTTP adapters against a mocked Sonex/LLM server: multiple sessions, outages, retries |
| `tests/test_api.py`, `tests/test_security.py` | Endpoints, auth, rate limits, body limits, cancellation |
