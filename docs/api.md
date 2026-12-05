# API reference

The backend is a FastAPI app (`app/main.py`). This page covers every route it serves.

- **Interactive docs.** When API docs are enabled, the OpenAPI spec is at
  `/openapi.json` and the interactive docs are at `/docs`. They are on by default,
  except when `ENVIRONMENT=production`; `ENABLE_API_DOCS` overrides that.
- **Base URL.** Locally it is `http://localhost:8000`. With Docker Compose the backend
  is only reachable from the frontend container.

## Conventions

### Authentication

When `API_AUTH_TOKEN` is set, every `/api/*` route needs this header:

```
Authorization: Bearer <API_AUTH_TOKEN>
```

- A missing or wrong token gets `401 unauthorized`.
- `/health` and `/ready` never need a token.
- In production, the backend refuses to start without a token.
- This token protects the backend. It is not a Sonex key: the Sonex and Groq keys never
  leave the server.

### Rate limiting

Routes that call a paid provider are limited to `RATE_LIMIT_PER_MINUTE` requests per
client address. Those routes are `voice-turn`, `chat`, `transcribe`, `synthesize`,
`tts`, `tts/stream` and `POST experiments/valmiki`.

- A client over the limit gets `429` with a `Retry-After` header.
- At most `MAX_CONCURRENT_TURNS` turns run at the same time.

### Request IDs

Send `X-Request-ID` to set your own ID; it is reused if it is short and uses only safe characters. Otherwise one is generated. The ID is returned
in three places:

- the `X-Request-ID` response header
- every error body
- the backend's log lines

### Errors

Every error has the same shape:

```json
{"error": {"code": "unsupported_audio_format", "message": "Unrecognised audio format. Supported: WAV, MP3, FLAC, OGG, WEBM, AAC, M4A.", "request_id": "04425cec3d9743b694b6fbaffd1e26f0"}}
```

| HTTP | Typical `code` | When |
|---|---|---|
| 400 | `invalid_audio` | Empty, corrupt or unreadable audio, including audio Valmiki rejects |
| 401 | `unauthorized` | Missing or wrong `API_AUTH_TOKEN` |
| 404 | `conversation_not_found`, `audio_not_found` | Unknown or expired ID |
| 413 | `audio_too_large`, `request_too_large` | Over 10 MB or 10 minutes (Valmiki's limits) |
| 415 | `unsupported_audio_format` | Not WAV, MP3, FLAC, OGG/Opus, WebM, AAC or M4A |
| 422 | `no_speech_detected`, `empty_message`, `text_too_long`, `unknown_voice`, `synthesis_rejected`, request validation errors | The input cannot be processed |
| 429 | `rate_limited`, `provider_rate_limited` | Our limit, or the provider's after retries |
| 502 | `provider_auth_failed`, `provider_rejected_request`, `provider_error` | The provider rejected our key or request, or returned an unusable response |
| 503 | `service_not_configured`, `provider_unavailable`, `provider_quota_exceeded` | Not configured (no `SONEX_API_KEY`), timeout or outage, or out of credits |

The codes come from `app/core/errors.py`. Provider messages are shortened to 200
characters and never include keys.

---

## System

### `GET /health`

Liveness check. It also reports which providers are configured. It never calls a
provider.

```json
{"status": "ok", "version": "0.1.0", "environment": "development",
 "services": {"stt": "sonex-valmiki", "tts": "sonex-panini", "llm": "Sonex Vyas", "web_search": null},
 "auth_required": false}
```

A value of `null` means the service is not configured: `web_search` needs
`GROQ_API_KEY`.

### `GET /ready`

Readiness check, used by Docker and Render. It confirms that two things are usable:
the conversation store and the temporary audio folder. It returns `200` with
`"status": "ready"`, or `503` with `"not_ready"`. It never calls a paid API.

```json
{"status": "ready", "checks": {"conversation_store": "ok", "audio_storage": "ok", "stt": "ok", "llm": "ok", "tts": "ok"}}
```

---

## Voice turns (the main API)

### `POST /api/v1/voice-turn`

A spoken turn runs through every stage: audio → Valmiki → LLM → Pāṇini.

The request is `multipart/form-data`:

| Field | Type | Default | Notes |
|---|---|---|---|
| `file` | file | required | WAV, MP3, FLAC, OGG/Opus, WebM, AAC or M4A. Max 10 MB and 10 minutes. |
| `conversation_id` | string | new conversation | Continue an existing conversation |
| `language` | `auto` \| `hi` \| `en` \| `hinglish` | conversation setting | Reply language. `hi`, `en` and `hinglish` are remembered for the conversation; `auto` follows the user. |
| `voice_id` | string | per-language default | From `GET /api/v1/tts/voices` |
| `synthesize` | bool | `true` | `false` returns text only |
| `include_audio_base64` | bool | `false` | Put the reply audio in the JSON instead of a temporary URL |
| `output_format` | `wav` \| `mp3` \| `ogg` \| `opus` | `SONEX_TTS_OUTPUT_FORMAT` | Format of the reply audio |
| `speed` | 0.5–2.0 | `SONEX_TTS_SPEED` | Speaking speed |

```bash
curl -X POST http://localhost:8000/api/v1/voice-turn \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -F "file=@question.wav" -F "language=auto"
```

The response (`TurnResponse`):

| Field | Meaning |
|---|---|
| `request_id`, `conversation_id` | Identifiers |
| `status` | `completed` (text and audio), `partial` (reply text, but speech failed), `failed` (no reply; the transcript is still returned and kept) |
| `transcript` | What Valmiki heard |
| `reply_text` | The assistant's reply, cleaned up for speech |
| `language` | `utterance`, `reply`, `source` (`explicit_request`, `preference`, `detected`, …), `script`, `reply_consistent` |
| `audio` | `url` (temporary, expires at `expires_at`) or `base64`, plus `content_type`, `format`, `duration_seconds` and `voice` |
| `errors` | One entry per failed stage: `stage`, `code`, `message`, `retryable` |
| `metadata` | Per-stage latency, usage and providers (see [experiment-results-schema.md](experiment-results-schema.md#1-pipeline-turn-pipelinemetadata)) |

A turn whose reply or speech failed still returns `200` with `status` set to `failed`
or `partial`, because the transcript is a useful result. The request fails outright
only when the audio cannot be transcribed.

### `POST /api/v1/chat`

The typed version of a turn: text → LLM → Pāṇini. The body is JSON:
`{"text": "...", ...}`, plus the same options as `voice-turn` except `file`. The
response has the same shape; `transcript` is the typed text.

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Authorization: Bearer $API_AUTH_TOKEN" -H "Content-Type: application/json" \
  -d '{"text": "Kal ka weather kaisa rahega?", "synthesize": false}'
```

---

## Conversations

| Method | Path | Body or query | Returns |
|---|---|---|---|
| POST | `/api/v1/conversations` | `{"conversation_id"?, "language"?, "system_prompt"? (≤ 4000 chars)}` | `201` with the conversation |
| GET | `/api/v1/conversations` | `?limit=1..200` (default 50) | Conversations, newest first |
| GET | `/api/v1/conversations/{id}` | | The conversation and its `turns` (role, content, language, metadata) |
| PATCH | `/api/v1/conversations/{id}` | `{"language"?, "title"?, "system_prompt"?}` | The updated conversation |
| DELETE | `/api/v1/conversations/{id}/turns` | | `{"conversation_id", "turns_removed"}`: clears the history and keeps the conversation |
| DELETE | `/api/v1/conversations/{id}` | | `204` |

A conversation is returned as `conversation_id`, `title`, `created_at`, `updated_at`,
`preferred_language`, `custom_system_prompt` and `turn_count`.

Conversations idle for longer than `CONVERSATION_TTL_HOURS` are deleted, with their
transcripts.

> There is one shared token and no per-user accounts. Anyone with the token can list
> every conversation. See [production-readiness.md](production-readiness.md).

---

## Speech only

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/transcribe` | Multipart `file`. Valmiki only: `text`, `speech_detected`, `language` (`source: "heuristic"`, because Valmiki returns no language), `duration_seconds`, `seconds_billed`, `latency`, `audio` |
| POST | `/api/v1/tts` | JSON `{text (≤ 20,000 chars), language?, voice_id?, output_format?, sample_rate?, speed?, include_audio_base64?}`. Returns `audio_url` (temporary), voice details, `chars_billed` and latency |
| POST | `/api/v1/tts/stream` | The same body. Streams WAV (a header, then PCM) sentence by sentence. Metadata comes in `X-Language`, `X-Voice-Id` and `X-Voice-Fallback` headers |
| GET | `/api/v1/tts/audio/{audio_id}` | Downloads generated audio. IDs are random and expire after `TTS_AUDIO_TTL_SECONDS` (default 15 min) |
| GET | `/api/v1/tts/voices` | `?language=hi\|en\|hinglish&refresh=false`: the Pāṇini catalogue, with the languages each voice speaks natively and is the default for |
| GET | `/api/v1/tts/config` | Supported languages, default voices and the maximum text length |
| GET | `/api/v1/tts/generations` | `?limit&status&language`: metadata of recent generations (no text unless `TTS_LOG_TEXT=true`) |
| POST | `/api/v1/synthesize` | JSON `{text, voice_id?}`. Returns the raw audio bytes, with metadata in `X-*` headers |
| GET | `/api/v1/voices` | The raw voice list |

```bash
curl -X POST http://localhost:8000/api/v1/transcribe \
  -H "Authorization: Bearer $API_AUTH_TOKEN" -F "file=@clip.mp3"
```

If Valmiki rejects a compressed file (MP3, M4A, OGG, WebM, AAC), the backend converts
it to 16 kHz mono WAV and tries once more. The original format is then reported in
`metadata.providers.stt_converted_from`. Set `STT_CONVERT_REJECTED_AUDIO=false` to
turn this off.

---

## STT experiments

These routes store one structured record per transcription, for accuracy experiments.
The record format is described in
[experiment-results-schema.md](experiment-results-schema.md#2-valmiki-experiment-record-sttexperimentrecord).

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/experiments/valmiki` | Multipart: `file`, `category`, `reference_text`, `expected_language`, `tags` (comma-separated), `notes`, `experiment`. A provider failure is stored and returned with `200` and `status: "error"` |
| GET | `/api/v1/experiments/valmiki/records` | `?experiment&category&limit` |
| GET | `/api/v1/experiments/valmiki/summary` | WER, CER, language accuracy and latency, overall and per category |
| GET | `/api/v1/experiments/valmiki/export` | All records as JSON Lines |

Each `POST` makes one paid Valmiki call.
