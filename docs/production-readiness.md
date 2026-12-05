# Production-readiness audit

Scope: the FastAPI backend, the Streamlit frontend, the provider adapters, the
conversation store, the evaluation tooling and the configuration. The audit covered
security, reliability, performance, code quality, testing, observability and privacy.

**Verdict.** The project is ready for a **single-user or trusted-team deployment** behind
`API_AUTH_TOKEN` and HTTPS. It is **not yet ready for public, multi-user exposure**: there
are no per-user accounts or data separation, and no spending cap (see Critical and High
below).

Test suite after the fixes: **276 passed**, 0 failed. The 10 live Sonex integration
tests are opt-in and were not run, to save credits.

---

## Critical: open

| # | Finding | Impact | Recommendation |
|---|---|---|---|
| C1 | **No user identity or data separation.** One shared API token. Anyone holding it can list, read and delete every conversation. | Reading other people's transcripts if the app is shared with untrusted users | Before multi-user use: per-user authentication (OIDC or a session login), an owner field on conversations, and filtering every query by owner. A deliberate design change, not a patch. |

## High

| # | Finding | Status |
|---|---|---|
| H1 | Rate-limit bypass: the limiter used the `Authorization` header as its key. With no token configured, every made-up header got a fresh bucket, so a client could spend credits without limit. | **Fixed.** The key is now the client address. Test: `test_rate_limit_cannot_be_bypassed_with_made_up_auth_headers` |
| H2 | `ENVIRONMENT=production` started without authentication (only a warning). | **Fixed.** It now refuses to start unless `API_AUTH_TOKEN` is set or `ALLOW_UNAUTHENTICATED=true` is set explicitly (for an authenticating proxy). Test: `test_production_requires_api_token` |
| H3 | The Streamlit UI has no login of its own. With Streamlit's default it listened on every network interface, so anyone on the network could use your credits through it. | **Fixed (documented commands).** All local run commands use `--server.address localhost`; Docker Compose publishes the UI on `127.0.0.1` only. To expose it, use a private Streamlit Cloud app or an authenticating proxy. |
| H4 | No spending cap. Rate limits slow spending, but nothing stops a steady 30 requests per minute per address. | **Open.** Recommendation: a daily budget (STT seconds, TTS characters, tokens) checked before each paid call, plus alerts on the Sonex dashboard. |
| H5 | The rate limiter and in-memory conversation store are per process. With `--workers N`, the limit is N times higher and conversations do not carry across workers. | **Open.** Run one worker (the default), or move both to a shared store (Redis or a database) before scaling out. |

## Medium

| # | Finding | Status |
|---|---|---|
| M1 | Error text from upstream providers was passed to clients and logs without a length limit. | **Fixed.** Collapsed to one line and capped at 200 characters. Test: `test_upstream_error_text_is_bounded` |
| M2 | Rejection of a chunked upload (no `Content-Length`) over the size limit was not tested. | **Fixed.** Test `test_chunked_body_over_limit_is_rejected`: 413, and STT is never called. |
| M3 | Personal recordings for evaluation could be committed to git. | **Fixed.** `evaluation/audio/*` is git-ignored. |
| M4 | SQLite stores transcripts and replies **in plaintext**. | Open. Use disk encryption or an encrypted database for sensitive use. Retention (24 h idle) limits exposure. |
| M5 | JSONL logs (`pipeline`, `tts`, `experiments`) grow without rotation. | Open. They hold no text by default, but rotate them with logrotate or a size cap. |
| M6 | Behind a reverse proxy, the client address is the proxy's, so all users share one rate-limit bucket. | Open (configuration). Run `uvicorn --proxy-headers --forwarded-allow-ips <proxy>`. |
| M7 | When a client disconnects, the turn is cancelled. A provider request already in flight is abandoned, and the provider may still bill it. | Accepted. Documented in `cancel_on_disconnect`. |
| M8 | No protection against slow-upload (slowloris) attacks at the application level. | Open. Terminate behind nginx or a cloud load balancer with request timeouts. |
| M9 | No metrics endpoint. Observability comes from structured logs and the JSONL turn log. | Open. Add Prometheus metrics (turn latency per stage, error codes, usage) if you run it as a service. |

## Low

- `StarletteDeprecationWarning` from the test client (testing only).
- The language detector is heuristic: Hinglish written fully in Devanagari is classified
  as Hindi. This is documented, and the user can choose the reply language explicitly.

---

## Controls verified in this audit

**Security**

- Secrets are `SecretStr`, never logged or included in `repr`, and only sent in the
  `Authorization` header. The frontend never reads `.env`.
- `.env` is git-ignored.
- Optional bearer token, compared in constant time (`hmac.compare_digest`). `/health`
  stays open, without secrets.
- Request body limit is enforced before parsing, both by `Content-Length` and by counting
  streamed bytes (413).
- Audio is checked by magic bytes, size and duration before any provider call.
- IDs:
  - conversation IDs are pattern-validated
  - audio file IDs are `secrets.token_hex(16)`, matched by a strict pattern, so there is no path traversal
  - `X-Request-ID` is sanitized
- SQLite queries are parameterized.
- Validation errors never echo the user's input.
- Interactive API docs are off in production.
- Audio downloads are sent with `Cache-Control: private, no-store` and `nosniff`.

**Reliability**

- Timeouts on every provider call, plus a total deadline for the LLM.
- Retries only for 429, 5xx and network errors, with backoff and jitter, and a capped
  `Retry-After`.
- STT `Idempotency-Key`, so a retry is never billed twice.
- Graceful degradation: an LLM failure keeps the transcript; a TTS failure keeps the
  reply text.
- A missing key disables only the affected stage (503 `service_not_configured`).
- Startup and shutdown clean up temporary audio. Background sweepers run retention.

**Performance**

- Reused `httpx` clients (connection pooling).
- A limit on concurrent turns (`MAX_CONCURRENT_TURNS`) keeps calls under Sonex's
  documented 5 requests per second.
- SQLite runs off the event loop (`asyncio.to_thread`).
- History is bounded by turns and characters, so prompt cost stays bounded.
- Stages run one after another (upload-and-wait). Streaming TTS and STT would shorten
  the time to first audio. This is documented and not claimed.

**Code quality**

- Typed Pydantic models at every boundary.
- One composition root (`app/container.py`) and provider interfaces.
- No duplicated AI logic in the frontend: it only calls the API.

**Testing**

- 276 offline tests:
  - unit tests
  - API tests
  - security tests
  - end-to-end tests through the real HTTP adapters against a mocked Sonex/LLM server
  - Streamlit `AppTest` against a real uvicorn backend
  - evaluation framework tests
- Live integration tests are opt-in.
- Gaps: no load test, and no browser test in CI (UI layout was checked manually with
  Playwright screenshots).

**Observability**

- Request ID on every log line and response.
- Optional JSON logs (`LOG_JSON=true`).
- A `PipelineMetadata` record for each turn: per-stage latency, usage, errors and
  provider request IDs.

---

## Data and audio retention policy

| Data | Where | How long | Notes |
|---|---|---|---|
| **User voice input** | Process memory during the request. Starlette may spool uploads over 1 MB to a temporary file. | Request only; the temporary file is deleted when the request ends | Our code never writes it to disk or logs. It is sent to Sonex Valmiki for transcription; Sonex's own retention follows their terms. |
| **Generated speech (TTS)** | `TTS_AUDIO_DIR` (default: system temp) | `TTS_AUDIO_TTL_SECONDS` (15 min), at most `TTS_AUDIO_MAX_FILES` (200); cleared at startup and shutdown | Random, unguessable IDs; `no-store` caching |
| **Transcripts and replies** | Conversation store: memory (lost on restart) or SQLite (`SQLITE_PATH`) | Until the user deletes them, or `CONVERSATION_TTL_HOURS` (24 h) after the last activity | Plaintext in SQLite (M4) |
| **Turn metadata** | `PIPELINE_LOG_PATH` | Until you delete it (M5) | No text, no audio: timings, languages, usage, errors |
| **TTS generation log** | `TTS_LOG_PATH` | Until you delete it | Text stored only as length + SHA-256, unless `TTS_LOG_TEXT=true` |
| **STT experiment records** | `STT_EXPERIMENT_LOG_PATH` | Until you delete it | Stores transcripts and reference text, only for experiment calls you make; audio is not stored |
| **Evaluation audio** | `data/eval/audio/` (synthetic), `evaluation/audio/` (your recordings) | Until you delete it | Your recordings are git-ignored |

To delete everything: delete the conversations (API or UI), then remove `data/` and the
TTS temp folder.

---

## Remaining limitations (summary)

1. Single-tenant: no per-user data separation (C1).
2. No spending cap (H4); no shared rate limiter or store for multiple workers (H5).
3. Plaintext transcripts in SQLite (M4); no log rotation (M5); no metrics endpoint (M9).
4. Upload-and-wait processing, not streaming.
5. Language detection is heuristic, because Valmiki returns no language.
6. No benchmark results yet: the evaluation framework is tested, but live runs are left
   to you, to keep your credits (see [evaluation.md](evaluation.md)).
