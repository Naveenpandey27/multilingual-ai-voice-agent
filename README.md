# Multilingual AI Voice Agent, powered by Sonex Labs

**A voice assistant that understands spoken Hindi, English and Hinglish and answers out
loud in the same language.** It uses Sonex Valmiki for speech-to-text, an
OpenAI-compatible LLM (Sonex Vyas by default) for the reply, and Sonex Pāṇini for
text-to-speech. The backend is FastAPI and the UI is Streamlit.

> This is an independent open-source project. It is not affiliated with, endorsed by
> or maintained by Sonex Labs or Groq. It needs your own API keys.

**Contents**

1. [Project overview](#1-project-overview) · 2. [Problem statement](#2-problem-statement) ·
3. [Features](#3-features) · 4. [Architecture](#4-architecture) ·
5. [Technology stack](#5-technology-stack) · 6. [How the voice pipeline works](#6-how-the-voice-pipeline-works) ·
7. [Sonex Valmiki integration](#7-sonex-valmiki-integration-speech-to-text) ·
8. [Sonex Pāṇini integration](#8-sonex-pāṇini-integration-text-to-speech) ·
9. [LLM integration](#9-llm-integration) · 10. [Installation](#10-installation) ·
11. [Environment variables](#11-environment-variables) · 12. [Running locally](#12-running-locally) ·
13. [Docker](#13-docker) · 14. [API endpoints](#14-api-endpoints) ·
15. [Evaluation methodology](#15-evaluation-methodology) · 16. [Benchmark results](#16-benchmark-results) ·
17. [Screenshots](#17-screenshots) · 18. [Known limitations](#18-known-limitations) ·
19. [Future improvements](#19-future-improvements) · 20. [Acknowledgements](#20-acknowledgements)

---

## 1. Project overview

You speak a question, in Hindi, English or a mix of the two. The agent:

1. transcribes it with **Sonex Valmiki**;
2. works out which language you spoke and which language to answer in;
3. writes a short reply with the conversation history, using an LLM;
4. speaks the reply with **Sonex Pāṇini**, in a voice that suits that language.

Each turn also returns a structured metadata record. It contains the latency of every
stage, the detected and reply languages, usage as billed by each provider, and any
errors. An evaluation framework turns these records into accuracy, latency and cost
reports.

| Stage | Provider | Endpoint |
|---|---|---|
| Speech-to-text | Sonex Valmiki | `POST https://api.sonexlabs.com/v1/transcribe` |
| Reply | Sonex Vyas (default), any OpenAI-compatible LLM, or an offline mock | `POST /v1/chat/completions` |
| Web search (optional) | Groq `openai/gpt-oss-20b` with the built-in `browser_search` tool | `POST https://api.groq.com/openai/v1/chat/completions` |
| Text-to-speech | Sonex Pāṇini | `POST https://api.sonexlabs.com/v1/speech` |

The Sonex integrations follow the official [API reference](https://docs.sonexlabs.com/api-reference)
and [OpenAPI spec](https://docs.sonexlabs.com/openapi.json). No endpoint, model or
parameter was guessed. Where the documentation is silent, the gap is written down in
[docs/valmiki-stt.md](docs/valmiki-stt.md) and [docs/panini-tts.md](docs/panini-tts.md).

## 2. Problem statement

Many Indian users speak Hinglish: Hindi and English mixed in one sentence, sometimes
in one phrase ("mujhe next week ki flight book karni hai"). Voice assistants built for
one language tend to handle this badly:

- **Recognition.** They mis-hear or drop the English words in Hindi speech, or the
  reverse.
- **Reply language.** They answer in a language the user did not use, or switch
  language between turns.
- **Speech.** The reply is read in a voice that cannot pronounce the other language.

This project builds a complete, measurable pipeline for this case. It does three
things:

- It keeps the conversation in the user's language, unless the user explicitly asks
  for another one.
- It chooses a native voice for each reply language.
- It records enough data about every turn to measure where the pipeline is slow or
  wrong.

It does not claim to solve these problems. It makes them visible and measurable.

## 3. Features

Everything listed here is implemented and covered by the offline test suite.

**Conversation**

- Voice turns (recorded in the browser or uploaded) and typed turns, with the same
  response format.
- Three reply languages: Hindi, English and Hinglish, plus "auto", which follows the
  user.
  - An explicit request such as "reply in English", "Hindi mein bolo" or "हिंदी में
    बताओ" switches the language and is remembered for the conversation.
- Multi-turn memory, kept within bounds: a maximum number of turns and characters is
  sent to the LLM, and idle conversations are deleted after a TTL. Conversations are
  stored in memory or in SQLite.
- Replies are cleaned up for speech: markdown, lists, URLs and citation marks are
  removed, and the number of sentences is limited.
- **Optional web search.** Questions that need live data, or that the main model cannot
  answer, are sent to Groq `gpt-oss` with `browser_search`. Each turn records which
  route it took.

**Speech**

- Supported input formats: WAV, MP3, FLAC, OGG/Opus, WebM, AAC and M4A, up to 10 MB and
  10 minutes (Valmiki's limits). The format is checked by magic bytes, not by file
  extension.
- If Valmiki rejects a compressed file, it is converted to 16 kHz mono WAV with PyAV
  and retried once.
- Each language has its own default voice ([config/voices.json](config/voices.json)),
  and a voice can be chosen per request.
- Generated audio is temporary: it gets a random ID and is deleted after 15 minutes by
  default.

**Reliability and security**

- Typed errors with a single error shape. Provider calls retry on 429 and 5xx with
  backoff, and respect `Retry-After`.
- A failed stage keeps the earlier results. If the LLM fails, the transcript is kept
  (status `failed`). If TTS fails, the reply text is kept (status `partial`). The UI
  offers "Retry reply" and "Generate audio".
- Bearer-token protection for `/api/*`, a per-client rate limit, a limit on concurrent
  turns, a request body limit, request IDs and a strict CORS configuration.
- Provider keys exist only in the backend. In production, the backend refuses to start
  without an access token.

**Measurement**

- Per-turn `PipelineMetadata`: latency per stage, languages, usage and errors. It holds
  no transcript or reply text.
- An STT experiment API that stores WER, CER, language-detection and latency records.
- An evaluation framework: 60 utterances and 12 conversation scenarios. Each paid step
  shows a cost estimate and asks before spending. The report produces CSVs, charts and
  a Markdown report.

**UI (Streamlit)**

- Assistant page with recording, upload and typing, language badges, audio playback,
  conversation history, a reply-language selector, a voice picker and an "Experiment
  panel" with per-stage latency.
- A "Speech lab" page to try transcription or speech generation on its own.

**Deployment**

- Docker images for the backend and frontend: non-root, read-only filesystem, health
  checks.
- `docker-compose.yml` for local use: the backend is not published outside the compose
  network.
- A Render Blueprint ([render.yaml](render.yaml)) for the free tier, and Cloud Run
  manifests in [deploy/cloudrun/](deploy/cloudrun/).

## 4. Architecture

```mermaid
flowchart LR
    user(["User"]) --> ui["Streamlit UI<br/>(no provider keys)"]
    ui -->|"HTTPS + Bearer token"| api["FastAPI<br/>auth · rate limit · request ID"]
    api --> agent["VoiceAgent pipeline"]
    agent -->|"1. audio"| valmiki["Sonex Valmiki<br/>speech-to-text"]
    agent -->|"2. language decision"| lang["LanguageManager"]
    agent -->|"3. history + transcript"| conv["ConversationManager"]
    conv --> router{"WebSearchRouter"}
    router -->|"most questions"| vyas["Sonex Vyas<br/>(or any OpenAI-compatible LLM)"]
    router -.->|"needs the web (optional)"| groq["Groq gpt-oss<br/>browser_search"]
    conv <--> store[("Conversations<br/>memory / SQLite")]
    agent -->|"4. reply text"| panini["Sonex Pāṇini<br/>text-to-speech"]
    agent --> meta[("Pipeline metadata<br/>JSON Lines")]
```

- **Interfaces first.** The pipeline depends only on abstract STT, LLM and TTS
  services. The concrete providers are wired in one place:
  [app/container.py](app/container.py).
- **One HTTP path.** Every provider call goes through `send_with_retries` in
  [app/services/http.py](app/services/http.py).

More diagrams (a voice-turn sequence, failure states, web-search routing and
deployment layouts) are in **[docs/architecture.md](docs/architecture.md)**.

### Repository layout

```
app/
  main.py               FastAPI app factory, middleware, error envelope
  container.py          composition root: settings -> concrete services
  api/                  routes (turns, conversations, STT, TTS, experiments), auth
  audio/                upload validation, WAV helpers, compressed-audio conversion
  conversation/         ConversationManager, memory, stores, ResponseFormatter
  core/                 settings, errors, logging, middleware, rate limiter, JSONL
  evaluation/           normalization, scoring, dataset, runner, report, cost estimates
  language/             language detection and the reply-language rules
  pipeline/             VoiceAgent orchestration, PipelineMetadata
  services/             HTTP layer; Valmiki STT, Pāṇini TTS, LLM adapters, web search
  speech/               voice selection, temporary audio, SpeechGenerator
config/                 system_prompt.txt, voices.json, pricing.json
frontend/               Streamlit app, BackendClient, theme, Dockerfile
evaluation/             evaluation dataset (text only); your own recordings (git-ignored)
scripts/                evaluate.py, STT experiment tools, TTS demo, schema export
tests/                  pytest suite (offline); tests/integration: opt-in live tests
docs/                   architecture, API, integrations, evaluation, deployment, schemas
deploy/cloudrun/        Cloud Run service and Cloud Build config
Dockerfile              backend image
docker-compose.yml      local stack: backend (private) + frontend (127.0.0.1)
render.yaml             Render Blueprint (backend, free tier)
requirements/           backend.txt, constraints.txt (pinned versions for images)
```

## 5. Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (the Docker images use 3.13) |
| Backend | FastAPI, Uvicorn, Pydantic v2, pydantic-settings, httpx |
| Frontend | Streamlit (`st.audio_input` for recording), httpx |
| Speech-to-text | Sonex Valmiki |
| LLM | Sonex Vyas (OpenAI-compatible); any OpenAI-compatible API; a mock for offline use |
| Web search | Groq `openai/gpt-oss-20b` or `-120b` with `browser_search` (optional) |
| Text-to-speech | Sonex Pāṇini |
| Audio | PyAV (bundles FFmpeg) for the compressed-audio fallback; the standard `wave` module |
| Storage | In-memory or SQLite conversations; JSON Lines logs; temporary audio files |
| Evaluation | jiwer (WER/CER), matplotlib (charts) |
| Testing | pytest, pytest-asyncio, `httpx.MockTransport`, Streamlit `AppTest` |
| Deployment | Docker, Docker Compose, Render Blueprint, Google Cloud Run manifests |

## 6. How the voice pipeline works

A voice turn is one `POST /api/v1/voice-turn` request. The stages run one after
another in [app/pipeline/voice_agent.py](app/pipeline/voice_agent.py):

| # | Stage | What happens |
|---|---|---|
| 1 | Validation | Format detected from magic bytes; size ≤ 10 MB; duration ≤ 10 min (read from the header for WAV). Invalid audio is rejected before any paid call. |
| 2 | Transcription | The whole file is uploaded to Valmiki. A rejected compressed file is converted to WAV and retried once. An empty transcript is reported as "no speech detected". |
| 3 | Language decision | The reply language is chosen in this order: an explicit request in the utterance, the conversation's preference, the detected language, the previous turn's language, the default. Valmiki returns no language, so detection uses the script and a Hinglish word list. |
| 4 | Reply | The system prompt, the recent history (within limits) and the transcript go to the LLM, through the web-search router if Groq is configured. The reply is cleaned up for speech. |
| 5 | Speech | The reply is sent to Pāṇini with the voice for the reply language. The audio is stored temporarily, or returned as base64. |
| 6 | Metadata | `PipelineMetadata` is returned in the response and appended to the pipeline log. |

> **Upload-and-wait, not streaming.** Each stage starts after the previous one has
> finished, and the reply comes back when all of them are done. Every response says so
> (`metadata.processing = "upload_and_wait"`). Sonex offers streaming TTS, which is
> used by `/api/v1/tts/stream` but not by voice turns. See
> [Future improvements](#19-future-improvements).

What happens when a stage fails:

| Failure | HTTP | `status` | What you still get |
|---|---|---|---|
| Invalid audio, or STT error | 4xx/5xx error | — | An error with a code and request ID; for invalid audio, no paid call was made |
| LLM error | 200 | `failed` | The transcript, which is also saved in the conversation |
| TTS error | 200 | `partial` | The transcript and the reply text |

More detail: [docs/conversation-and-pipeline.md](docs/conversation-and-pipeline.md).

## 7. Sonex Valmiki integration (speech-to-text)

Code: [app/services/stt/valmiki.py](app/services/stt/valmiki.py). Full notes:
[docs/valmiki-stt.md](docs/valmiki-stt.md).

- **Request.** `POST /v1/transcribe` with `multipart/form-data` (`file`) and
  `Authorization: Bearer <SONEX_API_KEY>`. Each upload carries an `Idempotency-Key`, so
  a retried request is not billed twice.
- **Formats and limits** (from the documentation): WAV, MP3, FLAC, OGG, Opus, WebM, AAC
  and M4A; up to 10 MB and 10 minutes. These limits are enforced before the upload.
  Only WAV has been verified against the live API so far. Other formats rely on the
  documentation plus the WAV-conversion fallback.
- **Response.** The transcript, duration and request ID. Undocumented fields are kept
  verbatim in `provider_metadata`.
- **No language field.** Valmiki does not report a language, so the language is
  detected from the transcript. Every response marks this with
  `language.source = "heuristic"`.
- **Script.** Hinglish speech often comes back in Devanagari, and was once seen in
  Urdu script. This affects both language detection and WER; see
  [Benchmark results](#16-benchmark-results).
- **Errors.** 401/403 → `provider_auth_failed`. 402 → `provider_quota_exceeded`. 429 →
  retried, then `provider_rate_limited`. 5xx and timeouts → retried, then
  `provider_unavailable`. A rejected file → `invalid_audio`, with a short, readable
  reason.
- **Rate limits** (documented): 5 requests per second (burst) and 120 per minute, per tenant.

## 8. Sonex Pāṇini integration (text-to-speech)

Code: [app/services/tts/panini.py](app/services/tts/panini.py) and
[app/speech/](app/speech/). Full notes: [docs/panini-tts.md](docs/panini-tts.md).

- **Requests.** `POST /v1/speech` returns a complete file. `POST /v1/speech/stream`
  returns audio as it is generated. Voices are listed with `GET /v1/voices`.
- **Options.** Output format (`wav`, `mp3`, `ogg`, `opus`), sample rate, speed
  (0.5–2.0) and voice.
- **Voice per language.** [config/voices.json](config/voices.json) maps Hindi, English
  and Hinglish to default voices. These were checked against the live voice catalogue.
  A request can choose any voice. If Pāṇini does not recognise a voice and falls back to
  its default, the response says so (`provider_fallback`).
- **Billing.** Pāṇini bills per character. The billed count is read from the
  `X-Chars-Billed` header and recorded with every turn.
- **Temporary audio.** Generated files get a random ID. They are served from
  `/api/v1/tts/audio/{id}` and deleted after `TTS_AUDIO_TTL_SECONDS` (default 900).
  Text is not logged unless `TTS_LOG_TEXT=true`.

## 9. LLM integration

Code: [app/services/llm/](app/services/llm/) and [app/conversation/](app/conversation/).

- **Sonex Vyas (default).** `LLM_PROVIDER=sonex`, `LLM_MODEL=vyas`, using the
  OpenAI-compatible `https://api.sonexlabs.com/v1/chat/completions` and the same
  `SONEX_API_KEY`.
- **Any OpenAI-compatible API.** Set `LLM_PROVIDER=openai_compatible` with
  `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.
- **Mock.** `LLM_PROVIDER=mock` is an offline echo bot. Use it to try the app and run the
  tests without spending credits.
- **Prompt.** The prompt is [config/system_prompt.txt](config/system_prompt.txt) (or
  `SYSTEM_PROMPT`), plus an instruction naming the reply language, plus the recent
  history (`MAX_HISTORY_TURNS`, `MAX_HISTORY_CHARS`).
- **Reply cleanup.** The `ResponseFormatter` removes markdown, lists, emojis, URLs and
  citation marks, and applies `REPLY_MAX_SENTENCES` and `REPLY_MAX_CHARS`. Replies cut
  off by the token limit are trimmed to the last complete sentence.
- **Web search (optional).** Set `GROQ_API_KEY` to turn it on.
  - Obvious live-data questions (news, weather, prices, scores, "search …", in
    English, Hinglish or Devanagari) go straight to Groq `openai/gpt-oss-20b` with
    `tools=[{"type": "browser_search"}]`.
  - Other questions go to the main model first. It is told to answer `[[WEB_SEARCH]]` if
    it needs the web. That marker, or a reply saying it has no information, hands the
    question to Groq.
  - If Groq fails, the main model's reply is used when there is a usable one.
  - `WEB_SEARCH_MODE` is `auto`, `always` or `off`. The route taken is recorded in
    `metadata.providers.llm_route`.

## 10. Installation

Requirements:

- Python 3.11 or newer
- a Sonex Labs API key, from the [Sonex dashboard](https://www.sonexlabs.com/dashboard)
- optionally, a Groq API key for web search
- optionally, Docker

```bash
git clone <your-fork-url> multilingual-voice-agent
cd multilingual-voice-agent

python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt      # backend + frontend + evaluation + tests

cp .env.example .env                 # Windows: copy .env.example .env
```

Then edit `.env` and set at least `SONEX_API_KEY`. `.env` is git-ignored; never commit
it.

| File | Contents |
|---|---|
| [requirements.txt](requirements.txt) | Everything for local development |
| [requirements/backend.txt](requirements/backend.txt) | Backend only (used by the backend image) |
| [frontend/requirements.txt](frontend/requirements.txt) | Frontend only: Streamlit and httpx |
| [requirements/constraints.txt](requirements/constraints.txt) | Pinned versions used to build the images |

## 11. Environment variables

Every setting, with a comment, is in **[.env.example](.env.example)**.
`tests/test_config.py` checks that the file loads unchanged. The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `SONEX_API_KEY` | (none) | Required for Valmiki, Pāṇini and Vyas. Backend only. |
| `API_AUTH_TOKEN` | (none) | Bearer token for `/api/*`. **Required when `ENVIRONMENT=production`.** Give the frontend the same value as `BACKEND_API_TOKEN`. |
| `ENVIRONMENT` | `development` | `production` turns off the API docs, requires a token and rejects `CORS_ALLOW_ORIGINS=*` |
| `LLM_PROVIDER` / `LLM_MODEL` | `sonex` / `vyas` | `sonex`, `openai_compatible` (+ `LLM_BASE_URL`, `LLM_API_KEY`) or `mock` |
| `GROQ_API_KEY` | (none) | Turns on web search. `GROQ_MODEL` is `openai/gpt-oss-20b` or `-120b`. |
| `WEB_SEARCH_MODE` | `auto` | `auto`, `always` or `off` |
| `CONVERSATION_BACKEND` | `memory` | `sqlite` stores conversations in `SQLITE_PATH` |
| `CONVERSATION_TTL_HOURS` | `24` | Idle conversations, and their transcripts, are deleted after this |
| `MAX_HISTORY_TURNS` / `MAX_HISTORY_CHARS` | `10` / `6000` | How much history is sent to the LLM |
| `RATE_LIMIT_PER_MINUTE` | `30` | Paid requests per client address |
| `MAX_CONCURRENT_TURNS` | `4` | Turns processed in parallel |
| `CORS_ALLOW_ORIGINS` | (none) | Comma-separated origins allowed to call the API from a browser |
| `STT_CONVERT_REJECTED_AUDIO` | `true` | Convert rejected compressed audio to WAV and retry once |
| `SONEX_TTS_OUTPUT_FORMAT` | `mp3` | `wav`, `mp3`, `ogg` or `opus` |
| `TTS_AUDIO_TTL_SECONDS` | `900` | Lifetime of generated audio files |
| `BACKEND_URL` / `BACKEND_API_TOKEN` | `http://localhost:8000` / (none) | **Frontend** settings: where the backend is, and its access token |

The frontend never reads `.env` and never receives a provider key.

## 12. Running locally

Run the backend and the frontend in two terminals, with the virtual environment active:

```bash
uvicorn app.main:app --reload                                   # API: http://localhost:8000 (docs at /docs)
streamlit run frontend/streamlit_app.py --server.address localhost   # UI: http://localhost:8501
```

- If you set `API_AUTH_TOKEN`, give the frontend the same value. In bash:
  `export BACKEND_API_TOKEN=...`. In PowerShell: `$env:BACKEND_API_TOKEN = "..."`.
- **To try it without spending credits,** set `LLM_PROVIDER=mock` and leave
  `SONEX_API_KEY` empty. Typed messages then run through the whole conversation flow
  with an echo bot. Voice and audio show a "not configured" message.

Run the tests:

```bash
pytest                                                    # offline: no network, no credits
RUN_SONEX_INTEGRATION=1 pytest -m integration             # opt-in: calls the real Sonex API (paid)
```

The offline suite uses three kinds of stand-in:

- fake providers;
- `httpx.MockTransport`, which runs the real Sonex and Groq adapters end to end against
  canned responses;
- a real Uvicorn server behind Streamlit `AppTest`, for the frontend tests.

## 13. Docker

```bash
cp .env.example .env          # set SONEX_API_KEY and API_AUTH_TOKEN
docker compose up --build     # UI on http://localhost:8501
```

- **Backend container.** It is not published outside the compose network. It runs as a
  non-root user with a read-only filesystem and a tmpfs for `/tmp`. Conversations are
  kept in SQLite on a named volume. Its health check uses `/ready`.
- **Frontend container.** It receives only `BACKEND_URL` and `BACKEND_API_TOKEN`, and
  is published on `127.0.0.1` only.
- **Backend image on its own:**

  ```bash
  docker build -t voice-agent-backend .
  docker run --env-file .env -p 127.0.0.1:8000:8000 voice-agent-backend
  ```

  The image binds `0.0.0.0:$PORT` (default 8000).

[docs/deployment.md](docs/deployment.md) covers the rest:

- running without Docker;
- Render's free tier ([render.yaml](render.yaml)) and its limits: 512 MB, sleeps when
  idle, no persistent disk;
- Cloud Run and Streamlit Community Cloud;
- every environment variable;
- troubleshooting.

## 14. API endpoints

When `API_AUTH_TOKEN` is set, every `/api/*` route needs
`Authorization: Bearer <API_AUTH_TOKEN>`. Errors always use the shape
`{"error": {"code", "message", "request_id"}}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and configured providers (never calls a provider) |
| GET | `/ready` | Readiness: conversation store and audio folder (503 if not ready) |
| POST | `/api/v1/voice-turn` | Voice turn: multipart `file` + options → transcript, reply, audio, metadata |
| POST | `/api/v1/chat` | Typed turn: JSON `{text, ...}`, same response |
| POST · GET | `/api/v1/conversations` | Create a conversation · list conversations |
| GET · PATCH · DELETE | `/api/v1/conversations/{id}` | History · change language, title or prompt · delete |
| DELETE | `/api/v1/conversations/{id}/turns` | Clear the history |
| POST | `/api/v1/transcribe` | Valmiki only |
| POST | `/api/v1/tts` · `/api/v1/tts/stream` | Pāṇini only: temporary audio URL · streamed WAV |
| GET | `/api/v1/tts/audio/{id}` · `/voices` · `/config` · `/generations` | Audio download, voices, TTS config, generation metadata |
| POST | `/api/v1/synthesize` · GET `/api/v1/voices` | Raw audio bytes · raw voice list |
| POST · GET | `/api/v1/experiments/valmiki` (+ `/records`, `/summary`, `/export`) | STT experiment records |

The full reference, with fields, examples and error codes, is in
**[docs/api.md](docs/api.md)**. When the docs are enabled (outside production), the
OpenAPI spec is served at `/openapi.json` and the interactive docs at `/docs`.

## 15. Evaluation methodology

The framework is in [app/evaluation/](app/evaluation/) and
[scripts/evaluate.py](scripts/evaluate.py). It is described in
[docs/evaluation.md](docs/evaluation.md).

- **Dataset.** 60 utterances (20 each in English, Hindi and Hinglish), tagged with
  numbers, technical terms, code-switching and names. There are also 12 multi-turn
  conversation scenarios: follow-ups, language switches, ambiguous questions,
  live-data requests and Hinglish.
- **Audio.** Your own recordings in `evaluation/audio/` are preferred; they are
  git-ignored. Missing clips can be generated with Pāṇini. Results from human and
  synthetic audio are always reported separately.
- **Verified references.** A reference counts as verified only after a person has
  listened to the clip (`scripts.evaluate verify`). The confirmation is tied to the
  audio's SHA-256.
- **STT metrics.** WER and CER at three normalization levels: `raw`, `standard` and
  `lenient`.
  - Script is never transliterated. Hinglish is scored against the reference written
    in the same script as the transcript.
  - Script mismatches and number-format differences are counted separately.
  - Also reported: Hinglish word recall, latency and real-time factor.
- **LLM checks.** Reply language, sentence limit, no markdown, expected keywords,
  clarifying questions and admitted limitations. Also latency and tokens.
- **TTS metrics.** Latency, billed characters, duration, speaking rate, whether a native
  voice was used, and round-trip CER (Valmiki's transcript of Pāṇini's audio).
- **End-to-end metrics.** Completed, partial and failed rates; latency per stage and in
  total (median and p90); errors by stage and code.
- **Cost.** Every paid command first prints an **estimate** and asks before spending.
  Costs are computed only from published prices ([config/pricing.json](config/pricing.json));
  where a price is not published, only usage is shown.
- **Human judgement.** Relevance, helpfulness, pronunciation and naturalness go into a
  separate ratings sheet and are never mixed with measured numbers.

```bash
python -m scripts.evaluate validate          # free: checks the dataset and audio
python -m scripts.evaluate plan all          # free: estimated usage and cost
python -m scripts.evaluate stt --limit 3     # paid: asks first
python -m scripts.evaluate report --run-id <id>
```

The format of every record is documented in
[docs/experiment-results-schema.md](docs/experiment-results-schema.md), with JSON
Schemas generated from the code in [docs/schemas/](docs/schemas/).

## 16. Benchmark results

> **Full benchmark evaluation pending: We have not yet completed our planned 60-utterance evaluation against the live APIs. The results currently reported are from our initial experiments using a smaller sample of test audio.**

### Valmiki STT: 10 synthetic clips

The clips were 4 Pāṇini sentences, plus 15 dB and 5 dB white-noise versions of 3 of
them: 35.8 s of audio in total. Source:
[docs/valmiki-stt.md §7](docs/valmiki-stt.md#7-sample-output-live-run-2026-12-04).

| Category | n | WER | CER | Language correct | p50 latency | RTF |
|---|---|---|---|---|---|---|
| code_switching | 1 | 0.091 | 0.064 | 1/1 | 2967 ms | 0.58 |
| hindi | 1 | 0.250 | 0.118 | 1/1 | 3052 ms | 0.94 |
| hinglish | 1 | 1.000 | 0.818 | 0/1 | 2884 ms | 0.91 |
| noisy | 6 | 0.447 | 0.327 | 4/6 | 2829 ms | 0.77 |
| short | 1 | 0.000 | 0.000 | 1/1 | 2436 ms | 2.30 |
| **overall** | **10** | **0.402** | **0.296** | **7/10** | **2884 ms** (p95 3940) | **0.94** |

What these numbers mean:

- **The Hinglish row reflects script, not recognition.** The transcript was word-for-word
  correct but written in Devanagari, while the reference was in Roman script. The
  evaluation framework was later built to score Hinglish against a same-script
  reference for this reason; this sample predates it.
- **Most Hindi errors are formatting:** *दस → 10*, *फ़ोन → फोन*.
- **Latency is about 2.4–3.9 s whatever the clip length.** A 1 s clip took 2.4 s, which
  suggests a large fixed overhead per request.

### Pāṇini TTS round trip: 4 sentences

Each sentence was synthesized by Pāṇini and transcribed back by Valmiki. Source:
[docs/panini-tts.md §6](docs/panini-tts.md#6-live-results-2026-12-04).

| Case | Voice | Pāṇini latency | Round-trip CER |
|---|---|---|---|
| Hindi sentence | Priya | 629 ms | 0.00 |
| English sentence | Diya | 628 ms | 0.00 |
| English with numbers | Diya | 1292 ms | 0.00 |
| Hinglish sentence | Shruti | 995 ms | not scored: Valmiki returned it in Urdu script |
| Streaming: time to response headers | Diya | 109 ms | — |

### Complete voice turns: 4 turns

These were 4 completed turns through Valmiki, Vyas and Pāṇini, recorded in the pipeline
log: 3 in Hindi and 1 in English, with 5.8–10.1 s of input audio. Each reply came back
in the language spoken.

| Stage | Median | Range |
|---|---|---|
| Valmiki STT | 3846 ms | 3568–4995 ms |
| Vyas LLM | 1010 ms | 801–1519 ms |
| Pāṇini TTS | 801 ms | 755–848 ms |
| **Total turn** | **5776 ms** | 5388–6870 ms |

The LLM used 364–446 tokens per turn. These turns predate web search, so no Groq
calls are included.

The same log has 5 failed voice uploads from that session. Valmiki rejected
compressed files with `invalid_audio`. That led to the WAV-conversion fallback
described in section 7, which has not yet been re-tested against the live API.

To produce real benchmark numbers, run the evaluation in
[section 15](#15-evaluation-methodology), ideally with your own recordings.

## 17. Screenshots

No screenshots are included yet. They will be added from a real session rather than
mocked up.

To add them:

1. Run the app with your own keys ([section 12](#12-running-locally)).
2. Capture the Assistant page (a voice turn with the Experiment panel open) and the
   Speech lab page.
3. Save them in `docs/screenshots/`, for example `assistant.png` and `speech-lab.png`,
   and link them here.

Before committing a screenshot, check it for personal information: names in
conversation history, transcripts of private speech, browser tabs or bookmarks, and
API tokens in the sidebar or developer tools.

## 18. Known limitations

- **Not real-time.** Turns are upload-and-wait. A complete turn took about 5.4–6.9 s in
  the live sample, and STT is the slowest stage.
- **No language from Valmiki.** The language is detected from the transcript. Hinglish
  written entirely in Devanagari is classified as Hindi, and Valmiki's script for
  Hinglish varies (Devanagari, and once Urdu).
- **Audio format handling needs further validation.** During testing, five non-WAV audio uploads were rejected by the live API. The application currently handles WAV uploads successfully. A fallback mechanism for converting unsupported audio formats to WAV has been implemented and tested against a stub server, but it has not yet been validated with the live Sonex API. Direct MP3 support and the required API input formats need further verification.
- **One shared token, no user accounts.** Anyone with the token can read every
  conversation. This is fine for a personal or demo deployment, but not for a
  multi-user service. See [docs/production-readiness.md](docs/production-readiness.md).
- **Single-process state.** The in-memory conversation store and the rate limiter belong
  to one process. With several workers or instances, use SQLite or a shared database,
  plus a shared rate limiter.
- **Render free tier.** The service sleeps after 15 minutes idle, takes about a minute
  to wake, and has no persistent disk, so conversations are lost on restart.
- **Web search** depends on Groq's `browser_search` tool, whose per-search fee is not
  published. Keyword routing can occasionally send a question to search when it is not
  needed, or miss one that is.
- **Full benchmark evaluation pending.** Initial live experiments have been conducted, but the planned 60-utterance evaluation against the live APIs has not yet been completed. See [section 16](#16-benchmark-results) for the results currently available..

## 19. Future improvements

None of these is implemented yet.

- Run the full evaluation with human recordings and publish the report.
- Streaming: Pāṇini streaming for voice-turn replies, and Sonex's WebSocket STT, to
  shorten the time to first audio.
- Per-user authentication and conversation isolation.
- A shared rate limiter and conversation store (for example Redis or Postgres) for
  multiple instances.
- Better Hinglish handling: transliteration-aware detection, and a decision on which
  script to use for Hinglish replies.
- Measure the WAV-conversion fallback and the web-search route against the live APIs.
- Screenshots and a short demo recording, made with consent.

## 20. Acknowledgements

- [Sonex Labs](https://www.sonexlabs.com) for the Valmiki, Pāṇini and Vyas APIs and their
  [documentation](https://docs.sonexlabs.com).
- [Groq](https://groq.com) for the `gpt-oss` models with `browser_search`.
- The open-source projects this is built on: FastAPI, Pydantic, Uvicorn, httpx,
  Streamlit, PyAV/FFmpeg, jiwer, matplotlib and pytest.

This project is not affiliated with or endorsed by Sonex Labs or Groq. Product names
belong to their owners.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Components, voice-turn sequence, failure states, web-search routing, deployment layouts |
| [docs/api.md](docs/api.md) | Every endpoint, with fields, examples and error codes |
| [docs/conversation-and-pipeline.md](docs/conversation-and-pipeline.md) | Conversation engine, language rules, pipeline stages, metadata |
| [docs/valmiki-stt.md](docs/valmiki-stt.md) | Valmiki API facts and gaps, STT experiments |
| [docs/panini-tts.md](docs/panini-tts.md) | Pāṇini behaviour, voices per language, TTS endpoints |
| [docs/evaluation.md](docs/evaluation.md) | Evaluation framework, normalization, cost, how to run it |
| [docs/experiment-results-schema.md](docs/experiment-results-schema.md) | Format of every result record, with [JSON Schemas](docs/schemas/) |
| [docs/deployment.md](docs/deployment.md) | Docker, non-Docker, Render, Cloud Run, Streamlit Cloud, troubleshooting |
| [docs/production-readiness.md](docs/production-readiness.md) | Security audit, data retention, remaining risks |

---

**Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md) · **Security:** see
[SECURITY.md](SECURITY.md) · **License:** [MIT](LICENSE)
