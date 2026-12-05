# Sonex Pāṇini text-to-speech: integration guide

This guide explains how the assistant turns its text replies into speech with Sonex
Labs' **Pāṇini** model.

- Provider adapter: [`app/services/tts/panini.py`](../app/services/tts/panini.py) (`PaniniTTSService`)
- Business layer: [`app/speech/`](../app/speech/) handles language policy, voice selection, temporary audio and metadata
- Voice configuration: [`config/voices.json`](../config/voices.json), kept separate from the code
- Endpoints: `/api/v1/tts`, `/api/v1/tts/stream`, `/api/v1/tts/audio/{id}`, `/api/v1/tts/voices`, `/api/v1/tts/config`, `/api/v1/tts/generations`

---

## 1. What the official documentation says

Sources: the [API reference](https://docs.sonexlabs.com/api-reference), the
[OpenAPI spec](https://docs.sonexlabs.com/openapi.json) and the
[TTS developer page](https://www.sonexlabs.com/developers/text-to-speech), checked on
2026-12-04. Voice data comes from the live `GET /v1/voices` catalogue.

| Topic | Documented behaviour |
|---|---|
| Endpoints | `POST /v1/speech` returns a complete file. `POST /v1/speech/stream` returns chunked audio, sentence by sentence. Base URL: `https://api.sonexlabs.com`. |
| Auth | `Authorization: Bearer vsk_...` |
| Body | `text` (required), `voice_id`, `language`, `speed` (0.5–2.0; out-of-range values are clamped), `output_format`, `sample_rate` |
| `language` | **Accepted but has no effect.** Pāṇini reads the language from the text. We send `"auto"`, the documented default. |
| Formats | `wav`, `mp3`, `ogg`, `opus` (Ogg container), `mulaw` (G.711 in WAV). The stream endpoint always returns WAV/PCM. |
| Sample rates | 8000, 16000, 22050, 24000 (default), 44100, 48000 |
| Text limits | 5,000 characters (`/v1/speech`), 20,000 (`/v1/speech/stream`). Longer text gets a `422`. |
| Languages | "250+" claimed; the register lists 223, including Hindi, Hinglish and Indian English |
| Voices | A voice is **one speaker**. It can read any supported language, but the **accent is the speaker's**. There are native-speaker voices for some languages. |
| Unknown `voice_id` | **Not an error.** Pāṇini uses its default voice and sets `X-Voice-Fallback: true`. |
| Response headers | `X-Request-Id`, `X-Chars-Billed`, `X-Voice-Fallback`, `X-Voice-Fallback-Reason` |
| Voice cloning | `POST /v1/voices/clone` with `name` plus exactly one of `file` (WAV/MP3, at least 10 s) or `audio_url`. It is synchronous. The free tier includes 2 clones. A clone keeps the reference speaker's accent. |
| Streaming | First chunk is claimed in under 200 ms. `Idempotency-Key` makes retrying an interrupted stream free within 10 minutes. |
| Pricing | $0.03125 per 1,000 characters, the same for all languages. The free tier is about 10 minutes of speech. Failed and timed-out requests are not billed. |
| Rate limits | 5 req/s burst and 120 req/min per tenant. `429` responses include `Retry-After`. |
| Errors | `401` key, `402` balance, `422` invalid input, `429` rate limit |

### Verified against the live catalogue

The account has 69 platform voices. Each one's `language` field is its native language,
which sets its accent:

| Text language | Native voices (examples) | Default in `config/voices.json` |
|---|---|---|
| Hindi | Priya, Shlok, Anchal, Riya, Golu, Pinki, Amit | **Priya** `lkwlapu6ab` |
| English | Diya, Kabir, Rahi, Jhanvi, Ishaan… (Indian); Liz, Mark, Adrian (American); George, Charlotte (British); Archie (Australian) | **Diya** `9b8fsavyez` (Indian) |
| Hinglish | **Shruti, Vikas, Neeraj** (listed by Sonex as native *Hinglish* voices) | **Shruti** `p938jm67mr` |

### Not documented, so not assumed

- **How numbers, dates, currency and punctuation are read.** We do not rewrite them.
  The live check below shows that English numbers are read correctly.
- **Whether a voice switches accent mid-sentence on mixed text.** You have to listen to
  judge this; see §6.
- **Whether spaces count as billed characters.** The live run shows
  `X-Chars-Billed` equal to the full string length, spaces included.
- **An Idempotency-Key for `/v1/speech`.** It is only documented for the stream, so we
  only send it there.

---

## 2. Design

```
LLM reply ─▶ SpeechGenerator ─────────────────────────────────▶ PaniniTTSService ─▶ Sonex
             1. clean markdown, reject empty text                 (HTTP, limits, retries,
             2. language: requested, or detected from the text     422/429/timeout mapping,
                - other scripts (Tamil, Chinese…) are rejected      long text via stream)
             3. VoiceSelector: config/voices.json + live catalogue
                - unknown voice_id is rejected (no silent fallback)
                - non-native voice gets an accent_note
             4. AudioFileStore: temp file, random ID, TTL
             5. JSONL metadata record (latency, voice, sizes, errors)
```

- **Voice configuration is data, not code.** To change which voice speaks each
  language, edit `config/voices.json` or set `SONEX_TTS_VOICE_ID` to force one voice
  everywhere. No business logic changes.
- **Supported languages are a policy.** `supported_languages` in the same file
  (`hi, en, hinglish`) decides what the assistant will speak, even though Pāṇini could
  read more.
- **Long text.** Up to 5,000 characters uses `/v1/speech` in the requested format.
  From 5,001 to 20,000 the service uses `/v1/speech/stream`, retries an interrupted
  stream with the same `Idempotency-Key` (so it is not billed twice), and returns one
  WAV file with corrected header sizes. Over 20,000 is rejected locally without calling
  the API.
- **Temporary audio.**
  - Files are written to `<system temp>/voice-agent-tts/` with random 128-bit names,
    exclusive-create and owner-only permissions.
  - They expire after 15 minutes and are swept every minute; at most 200 are kept.
  - Everything is deleted at shutdown, and leftovers from a crash are purged at startup.
  - Downloads accept only IDs this process issued, so there is no path traversal.
- **Privacy.** Logs and records contain sizes, timings, IDs and a SHA-256 of the text,
  never the text, audio or key. Set `TTS_LOG_TEXT=true` to keep the text in records
  during experiments.
- **Voice turns** use the same generator. If speech fails, the reply text is still
  returned along with an `audio_error`.

### Error handling

| Situation | Where it is caught | API response |
|---|---|---|
| Empty or markdown-only text | before any API call | `422 empty_text` |
| Text in an unsupported script, or `language` not hi/en/hinglish | before any API call | `422 unsupported_language` |
| `voice_id` not in the catalogue | before any API call | `422 unknown_voice` |
| Over 20,000 characters, or invalid speed/format/sample rate | request validation | `422` |
| Pāṇini `422` | adapter | `422 synthesis_rejected` |
| `401` / `402` | adapter (not retried) | `502 provider_auth_failed` / `503 provider_quota_exceeded` |
| `429` | retried with `Retry-After`, then raised | `429 provider_rate_limited` |
| Timeout, network error or 5xx | retried with backoff, then raised | `503 provider_unavailable` |
| Expired or unknown audio ID | storage | `404 audio_not_found` |

---

## 3. API

### `POST /api/v1/tts`: generate speech and metadata

```bash
curl -X POST http://localhost:8000/api/v1/tts \
     -H "Content-Type: application/json" \
     -d '{"text": "नमस्ते! Aapka order kal tak aa jayega.", "output_format": "mp3"}'
```

Optional fields: `language` (`auto`|`hi`|`en`|`hinglish`), `voice_id`,
`output_format`, `sample_rate`, `speed`, and `include_audio_base64`.

Real response (2026-12-04):

```json
{
  "audio_id": "48ed01f29f7c452349f1b578a1d840ec",
  "audio_url": "http://127.0.0.1:8765/api/v1/tts/audio/48ed01f29f7c452349f1b578a1d840ec",
  "expires_at": "2026-12-04T17:08:55Z",
  "content_type": "audio/mpeg",
  "format": "mp3",
  "sample_rate": 24000,
  "size_bytes": 18957,
  "duration_seconds": null,
  "language": {"code": "hinglish", "source": "detected"},
  "voice": {"id": "p938jm67mr", "name": "Shruti", "native_language": "Hinglish",
            "source": "language_default", "accent_note": null, "provider_fallback": false},
  "chars": 38,
  "chars_billed": 38,
  "latency": {"api_ms": 895.0, "total_ms": 895.0, "attempts": 1},
  "provider": {"name": "sonex-panini", "endpoint": "/v1/speech", "request_id": "5ebc0e06-…"},
  "record_id": "dafcbda905b94578a1d02cd84c8e574e",
  "audio_base64": null
}
```

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/tts/audio/{audio_id}` | The audio file (`Cache-Control: private, no-store`; expires) |
| `POST /api/v1/tts/stream` | Streams WAV while it is synthesized (lowest time to first audio). Voice and language are in the `X-Voice-Id` and `X-Language` headers. |
| `GET /api/v1/tts/voices?language=hinglish` | Voices with `native_for` and `default_for` |
| `GET /api/v1/tts/config` | Supported languages and default voices |
| `GET /api/v1/tts/generations?language=hi&status=error` | Metadata records |
| `POST /api/v1/synthesize` | Raw audio bytes with `X-Language`, `X-Voice-Id` and `X-Latency-Ms` headers |

---

## 4. Audio playback examples

**Command line** (backend running). The script saves the file and opens it in your
default player:

```powershell
python -m scripts.tts_demo "नमस्ते! आपका order कल शाम तक पहुँच जाएगा।"
python -m scripts.tts_demo "Yaar, kal meeting kitne baje hai?" --voice wy4px43zap --speed 1.1
```

Example output:

```
Language : hinglish (detected)
Voice    : Shruti [p938jm67mr] via language_default
Audio    : mp3, 18957 bytes, 38 chars billed
Latency  : Pāṇini 895 ms, end-to-end 1971 ms
Saved to : data\tts_demo\48ed01f29f7c452349f1b578a1d840ec.mp3
```

**Browser.** `audio_url` can be used directly as an audio source:

```html
<audio controls autoplay src="http://localhost:8000/api/v1/tts/audio/48ed01f29f7c452349f1b578a1d840ec"></audio>
```

**Streaming playback** of audio as it arrives (Python, PCM via `sounddevice`):

```python
import httpx, sounddevice as sd   # pip install sounddevice

with httpx.stream("POST", "http://localhost:8000/api/v1/tts/stream",
                  json={"text": "Hello! This starts playing immediately.", "sample_rate": 24000},
                  timeout=60) as r, sd.RawOutputStream(samplerate=24000, channels=1, dtype="int16") as out:
    header_skipped = False
    for chunk in r.iter_bytes():
        if not header_skipped:          # first chunk starts with a 44-byte WAV header
            chunk, header_skipped = chunk[44:], True
        out.write(chunk)
```

**Streamlit.** The **🔊 Speak** tab lets you choose the language, a voice (labelled
with its native languages), format and speed. It plays the result and shows latency,
the accent note and metadata. The sidebar's **Assistant voice** applies to
conversation replies.

---

## 5. Tests

**Unit tests** (offline, mocked Sonex):

```powershell
pytest tests/test_panini_service.py -v     # request contract per language, limits, long text via stream,
                                           # 422/401/402/429/timeout, stream retries, log privacy
pytest tests/test_speech_generation.py -v  # language policy, voice selection, accent notes,
                                           # empty/unsupported input, temp storage, metadata
pytest tests/test_tts_api.py -v            # endpoints, error envelope, downloads, streaming, cleanup
```

| Required case | Covered by |
|---|---|
| Hindi, English, Hinglish | `test_sends_documented_body_for_each_language`, `test_detects_language_and_uses_its_default_voice` |
| Long text | `test_long_text_uses_stream_endpoint_and_returns_valid_wav`, `test_interrupted_stream_is_retried_with_same_idempotency_key`, `test_text_over_20000_chars_rejected_locally` |
| Punctuation and numbers | `test_numbers_and_punctuation_are_not_rewritten`, `test_numbers_and_punctuation_pass_through_but_markdown_is_removed` |
| Empty input | `test_empty_input_never_calls_api`, `test_empty_input_rejected`, API `empty_text` |
| Unsupported language | `test_unsupported_language_text_rejected` (Tamil, Chinese, Russian), `test_unsupported_language_code_rejected` |
| API timeout | `test_timeout_exhausts_retries`, `test_stream_timeout_before_first_byte_is_retried`, `test_tts_provider_timeout_returns_503` |

**Integration tests** (live; about 170 TTS characters and about 15 s of STT):

```powershell
$env:RUN_SONEX_INTEGRATION = "1"
pytest tests/integration/test_panini_live.py -m integration -v -s
```

These tests:
- check that every voice in `config/voices.json` still exists (free),
- synthesize Hindi, English, Hinglish and a numbers sentence, then transcribe each with
  Valmiki to confirm it is intelligible,
- check the streaming endpoint's first chunk, and
- confirm that an unknown voice is rejected before anything is billed.

---

## 6. Live results (2026-12-04)

The round trip is Pāṇini → Valmiki, with WAV at 16 kHz and the configured default voices.

| Case | Voice | Pāṇini latency | What Valmiki heard | CER |
|---|---|---|---|---|
| Hindi: नमस्ते, आज मौसम बहुत अच्छा है। | Priya | 629 ms | नमस्ते, आज मौसम बहुत अच्छा है। | 0.00 |
| English: Your appointment is confirmed for tomorrow. | Diya | 628 ms | identical | 0.00 |
| Numbers: Your total is 250 rupees, due on 5 March. | Diya | 1292 ms | identical | 0.00 |
| Hinglish: Yaar, kal meeting kitne baje hai? | Shruti | 995 ms | یار، کل میٹنگ کتنے بجے ہے؟ | (see below) |
| Stream: time to response headers | Diya | 109 ms | n/a | n/a |

- **Hindi, English and numbers are reproduced exactly.** Numbers in English text are
  spoken correctly.
- **Hinglish is spoken intelligibly.** Every word was recognised. However, Valmiki
  wrote it in **Urdu (Perso-Arabic) script**, whereas in the earlier STT experiment a
  Hindi voice reading the same sentence came back in Devanagari. Spoken Hindustani is
  the same for Hindi and Urdu, so Valmiki's choice of script varies. That matters for
  the full voice pipeline (see the open questions below).
- **Latency** was about 0.6–1.3 s for a complete short file, and about 0.1 s to the
  first streamed bytes. For live replies, streaming will feel much faster.
- **Billing:** `X-Chars-Billed` equalled the full text length, including spaces and
  punctuation.

### Open questions to test by listening

1. Does a Hindi voice (Priya) or a Hinglish voice (Shruti) sound more natural on
   Roman-script Hinglish? Compare with `python -m scripts.tts_demo "..." --voice <id>`.
2. How are Hindi numerals and dates read (*₹1,299*, *12/05*, *10:30*)?
3. Do mixed sentences keep one consistent accent?
