# Sonex Valmiki speech-to-text: integration and experiment guide

This guide covers how the project uses Sonex Labs' **Valmiki** model to transcribe
uploaded recordings, how every transcription is captured as a structured experiment
record, and how to run and extend the evaluation.

- Implementation: [`app/services/stt/valmiki.py`](../app/services/stt/valmiki.py) (`ValmikiService`)
- Experiment records: [`app/evaluation/experiments.py`](../app/evaluation/experiments.py) and [`stt_experiment.py`](../app/evaluation/stt_experiment.py)
- Endpoints: `POST /api/v1/transcribe` and `/api/v1/experiments/valmiki/*`

---

## 1. What the official documentation says

Sources: the [API reference](https://docs.sonexlabs.com/api-reference), the
[OpenAPI spec](https://docs.sonexlabs.com/openapi.json) and the
[Speech-to-Text developer page](https://www.sonexlabs.com/developers/speech-to-text),
checked on 2026-12-04.

| Topic | Documented behaviour |
|---|---|
| Endpoint | `POST https://api.sonexlabs.com/v1/transcribe` for complete files; `wss://api.sonexlabs.com/v1/transcribe/stream` for live audio |
| Authentication | `Authorization: Bearer vsk_...` (`X-Api-Key` is also accepted). Query-string `api_key` is only for WebSocket clients that cannot set headers. |
| Request | `multipart/form-data` with the audio in a `file` field, **or** the raw audio body with a matching `Content-Type` |
| Formats | WAV, MP3, FLAC, OGG, Opus, WebM, AAC, M4A (documented). Only WAV has been verified live in this project. If Valmiki rejects a compressed file as unreadable, `ValmikiService` converts it to 16 kHz mono WAV with PyAV and retries once. A converted WAV must still fit the 10 MB limit, which is about 5 minutes of audio. |
| Limits | 10 MB and 10 minutes per file (longer audio: split it or use the stream) |
| Languages | Detected automatically, including switches mid-sentence (Hindi and English is the documented example). There is **no language parameter**. |
| Response | `{text, duration_seconds, model, request_id, seconds_billed}`; empty `text` means no speech was recognised (not an error) |
| Language metadata | **Not returned.** There are also no confidence scores, word timestamps or speaker labels. |
| Errors | `400` unreadable audio, `401` bad key, `402` insufficient balance, `413` too large or long, `415` unsupported format, `429` rate limit, `503` busy. Body: `{"error", "message"}`. |
| Rate limits | 5 req/s burst and 120 req/min sustained, per tenant. `429` responses include `Retry-After` and `limit_type`. |
| Idempotency | An `Idempotency-Key` header makes retries safe: a repeat within 10 minutes returns the original result with `seconds_billed: 0`. |
| Billing | $0.00525 per minute of audio, billed per second. Rejected audio is not billed. The free tier includes 10 minutes. |

### What the documentation does not provide

1. **An exhaustive list of supported languages.** Marketing pages say "100+ languages".
   The developer page links tested-language pages (Hindi, Hinglish, Bengali, Urdu, Tamil,
   Telugu, Marathi, Kannada, Malayalam, Gujarati, Punjabi, several Arabic variants,
   Vietnamese) but no canonical list or language codes.
2. **The detected language in the response.** Valmiki detects the language internally
   but does not return it. This project therefore infers it from the transcript (see §3).
3. **Output-script rules.** The docs only say text is returned "in the language that
   was spoken". They don't say which script Hinglish or code-switched speech is written
   in. The sample run below shows what happens in practice.
4. **Accuracy and latency figures.** None are published; Sonex recommends testing 20–50
   of your own clips, which is what the experiment workflow is for.
5. **Exact multipart rules** such as whether the `file` part's Content-Type matters.
   We send the detected MIME type, which works.

---

## 2. Implementation

`ValmikiService.transcribe(audio)`:

1. **Validates before upload** ([`validate_audio`](../app/audio/validation.py)).
   - Format comes from the file's **magic bytes**, not the filename or client Content-Type.
   - Only Valmiki's documented formats are accepted. Size is capped at 10 MB, and WAV
     duration at 10 minutes. Other formats are checked for duration by Valmiki, which
     returns `413`.
   - Path components are stripped from filenames.
2. **Sends securely.** The upload is HTTPS multipart with the key in the
   `Authorization` header. The key is never in the URL and never logged; it is held as
   a `SecretStr` and read only from environment variables or `.env`.
3. **Retries safely.** Timeouts, network errors, `429` and `503` are retried with
   exponential backoff, honouring `Retry-After`. Every retry reuses one
   `Idempotency-Key`, so a retry is never billed twice.
4. **Maps errors.**

   | Valmiki | Our exception | API response |
   |---|---|---|
   | 400 | `AudioValidationError` | `400 invalid_audio` |
   | 413 | `AudioTooLargeError` | `413 audio_too_large` |
   | 415 | `UnsupportedAudioFormatError` | `415 unsupported_audio_format` |
   | 401/403 | `ProviderAuthError` (not retried) | `502 provider_auth_failed` |
   | 402 | `ProviderQuotaError` | `503 provider_quota_exceeded` |
   | 429 after retries | `ProviderRateLimitError` | `429 provider_rate_limited` + `Retry-After` |
   | timeout / 5xx after retries | `ProviderUnavailableError` | `503 provider_unavailable` |
   | schema mismatch | `ProviderError` | `502 provider_error` |

5. **Measures latency.** `latency_ms` is the round-trip of the successful request.
   `total_latency_ms` includes failed attempts and backoff. `real_time_factor` is latency
   divided by audio duration.
6. **Captures metadata without guessing.** The response is validated against the
   documented schema. Any extra fields Sonex adds later are kept verbatim in
   `provider_metadata` and never interpreted, so if a language field appears it will
   show up there.
7. **Logs privately.** Logs contain duration, format, latency, attempts, transcript
   length and Sonex `request_id`. They never contain the key, the audio, the transcript
   text or the user's filename. A unit test enforces this.

---

## 3. Language detection

Valmiki returns no language. The API therefore runs
[`detect_language`](../app/language/detector.py) on the transcript and labels the result
`"source": "heuristic"`. The detector:

- Treats ≥85% Devanagari letters as Hindi, and a real mix of Devanagari and Latin as
  Hinglish.
- Treats Latin text with enough romanized-Hindi function words (*hai, nahi, kya…*) as
  Hinglish; other Latin text is English.

Known limitation (found by the sample run): Valmiki writes Hinglish speech in Devanagari
(*यार, कल मीटिंग कितने बजे है?*), so Hindi-dominant Hinglish is labelled **Hindi**.
Telling them apart needs detection of English loanwords written in Devanagari
(*मीटिंग*); see the next steps in §8.

---

## 4. Running it

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload          # interactive docs: http://localhost:8000/docs
```

### Example API requests

**Transcribe only:**

```bash
curl -X POST http://localhost:8000/api/v1/transcribe \
     -F "file=@recording.wav;type=audio/wav"
```

**Transcribe and save an experiment record:**

```bash
curl -X POST http://localhost:8000/api/v1/experiments/valmiki \
     -F "file=@recording.m4a" \
     -F "category=code_switching" \
     -F "expected_language=hinglish" \
     -F "reference_text=मुझे next week की flight book करनी है" \
     -F "tags=female,office-noise,phone-mic"
```

**Python:**

```python
import httpx

with open("recording.wav", "rb") as f:
    r = httpx.post(
        "http://localhost:8000/api/v1/transcribe",
        files={"file": ("recording.wav", f, "audio/wav")},
        timeout=60,
    )
r.raise_for_status()
print(r.json()["text"], r.json()["latency"]["api_ms"])
```

**Review results:**

```bash
curl "http://localhost:8000/api/v1/experiments/valmiki/summary?experiment=sample-run"
curl "http://localhost:8000/api/v1/experiments/valmiki/records?category=hinglish&limit=20"
curl -O "http://localhost:8000/api/v1/experiments/valmiki/export"
```

In the browser, the Streamlit app's **🧪 Transcribe** tab does the same: upload a clip,
optionally add a reference text and category, then view the transcript, language,
latency and WER/CER.

---

## 5. Running the experiment

### Step 1: build a test corpus

**Synthetic corpus (quick, labelled).** Pāṇini TTS speaks each sentence in
[`experiments/test_cases.json`](../experiments/test_cases.json). Noise variants are
mixed locally at 15 dB and 5 dB SNR, speed variants use 0.75× and 1.5×, and accent
variants use each English voice.

```powershell
python -m scripts.generate_synthetic_corpus --dry-run                  # plan + character count
python -m scripts.generate_synthetic_corpus                            # all 28 clips (~2,200 TTS chars)
python -m scripts.generate_synthetic_corpus --only hindi_01 hinglish_01 --out data/corpus/sample
```

**Real recordings (essential).** Synthetic speech is cleaner than real speech, so
treat it as an optimistic baseline. Record real speakers, ideally 20–50 clips covering
every category, accents and speeds, phone and laptop microphones, and real background
noise (traffic, café, fan). Then write a manifest next to the files:

```csv
path,category,expected_language,reference_text,tags,notes
asha_hindi_1.m4a,hindi,hi,आज मौसम बहुत अच्छा है,"female,phone-mic",
ravi_hinglish_1.wav,hinglish,hinglish,यार कल मीटिंग कितने बजे है,"male,laptop-mic,cafe-noise",
fast_english.mp3,speed,en,Can you book a cab to the airport,"male,fast",
```

Write reference text in the script you consider correct. Valmiki writes Hinglish in
Devanagari (see §7).

### Step 2: run it

```powershell
python -m scripts.run_valmiki_experiment data/corpus/synthetic/manifest.csv --experiment synthetic-v1
python -m scripts.run_valmiki_experiment recordings/manifest.csv --experiment real-v1
```

Each clip is transcribed in sequence (paced under the rate limit) and appended to
`data/experiments/valmiki_stt.jsonl`, and a summary table is printed. An auth or
balance error stops the run. Other failures (timeouts, rejected audio) are recorded
as `status: "error"` and the run continues.

### Step 3: analyse

```python
import pandas as pd
df = pd.json_normalize(pd.read_json("data/experiments/valmiki_stt.jsonl", lines=True).to_dict("records"))
df.groupby("category")[["accuracy.wer", "accuracy.cer", "latency.api_ms"]].describe()
```

---

## 6. Experiment record schema

One JSON object per line. The audio itself is never stored, only its SHA-256.

```json
{
  "record_id": "9a363fbbe33b47d5a7493254dbbc160f",
  "created_at": "2026-12-04T16:33:12.865097Z",
  "experiment": "sample-run",
  "status": "ok",
  "category": "code_switching",
  "tags": ["gender:female", "synthetic", "voice:Pinki"],
  "notes": "Synthetic (Sonex Panini TTS)",
  "audio": {
    "filename": "codeswitch_01.wav", "format": "wav", "size_bytes": 164844,
    "sha256": "9cbeba89e9393e468a0924c8e7d7cec43b0d869e99278dad4acb3cf4af86f6c8",
    "local_duration_seconds": 5.15
  },
  "reference_text": "मुझे next week की flight book करनी है, preferably Monday morning।",
  "transcription": {
    "text": "मुझे next week की flight बुक करनी है, preferably Monday morning.",
    "speech_detected": true, "model": "valmiki", "provider": "sonex-valmiki",
    "request_id": "4cadcd8e-75f4-4589-977d-91d92726d66b",
    "duration_seconds": 5.15, "seconds_billed": 5.15, "provider_metadata": {}
  },
  "language": {
    "detected": "hinglish", "confidence": 0.696, "source": "heuristic",
    "provider_language": null, "expected": "hinglish", "matches_expected": true,
    "devanagari_ratio": 0.196, "romanized_hindi_ratio": 0.0
  },
  "accuracy": {"wer": 0.0909, "cer": 0.0635},
  "latency": {"api_ms": 2967.3, "total_ms": 2967.4, "attempts": 1, "real_time_factor": 0.576},
  "error": null
}
```

WER and CER ignore case and punctuation (including the Devanagari danda `।`). For Hindi
and Hinglish, **CER is usually more informative** than WER.

---

## 7. Sample output (live run, 2026-12-04)

This run used 10 synthetic clips: four Pāṇini sentences plus 15 dB and 5 dB noise
variants of three of them. It used 35.8 s of transcription. Latency was measured from
the development machine, so it includes network distance to Sonex.

```
[1/10] hindi_01.wav                         3052 ms lang=hi       WER=0.25 CER=0.12
      → कल सुबह 10 बजे मुझे बैंक को फोन करने की याद दिलाना है।
[2/10] hinglish_01.wav                      2884 ms lang=hi       WER=1.00 CER=0.82
      → यार, कल मीटिंग कितने बजे है? मुझे याद नहीं आ रहा।
[3/10] codeswitch_01.wav                    2967 ms lang=hinglish WER=0.09 CER=0.06
      → मुझे next week की flight बुक करनी है, preferably Monday morning.
[4/10] short_en.wav                         2436 ms lang=en       WER=0.00 CER=0.00
      → Yes, please.
...
category          n  err     WER     CER   lang✓   p50 ms   p95 ms    RTF
-------------------------------------------------------------------------
code_switching    1    0   0.091   0.064    100%     2967     2967   0.58
hindi             1    0   0.250   0.118    100%     3052     3052   0.94
hinglish          1    0   1.000   0.818      0%     2884     2884   0.91
noisy             6    0   0.447   0.327     67%     2829     3940   0.77
short             1    0   0.000   0.000    100%     2436     2436   2.30
OVERALL          10    0   0.402   0.296     70%     2884     3940   0.94
```

A `POST /api/v1/transcribe` response (5 dB noisy Hindi clip):

```json
{
  "text": "कल सुबह 10 बजे मुझे बैंक को फोन करने की याद दिलानी है।",
  "speech_detected": true,
  "language": {"code": "hi", "confidence": 1.0, "source": "heuristic", "provider_language": null},
  "duration_seconds": 3.25,
  "model": "valmiki",
  "provider": "sonex-valmiki",
  "provider_request_id": "6d94aec8-4812-4628-be0e-62d7ce71189e",
  "seconds_billed": 3.25,
  "latency": {"api_ms": 3727.0, "total_ms": 3727.1, "attempts": 1, "real_time_factor": 1.147},
  "audio": {"filename": "hindi_01_noise5db.wav", "format": "wav", "size_bytes": 104044},
  "provider_metadata": {}
}
```

An invalid upload (a Markdown file sent as `audio/mpeg`) is rejected before reaching
Valmiki, so nothing is billed:

```json
{"error": {"code": "unsupported_audio_format",
           "message": "Unrecognised audio format. Supported: WAV, MP3, FLAC, OGG, WEBM, AAC, M4A.",
           "request_id": "04425cec3d9743b694b6fbaffd1e26f0"}}
```

### What the sample shows

- **Hinglish is recognised correctly but written in Devanagari.** The transcript of
  *"Yaar, kal meeting kitne baje hai?"* is word-for-word right (*यार, कल मीटिंग कितने
  बजे है?*), yet WER is 1.0 because the reference is in Roman script. WER is
  script-sensitive, so Hinglish references must use Valmiki's script, or scoring must
  transliterate first.
- **Code-switched speech keeps English in Latin script** (*next week, flight,
  preferably Monday morning*) with occasional transliteration (*book → बुक*).
- **Hindi errors are mostly normalization**, not recognition: *दस → 10* (number
  formatting), *फ़ोन → फोन* (nukta), and an added *है*.
- **White noise at 15 dB and 5 dB SNR barely affected accuracy** in this small sample.
- **Latency is about 2.4–3.9 s per request** regardless of clip length (a 1 s clip took
  2.4 s), which suggests a large fixed overhead. Live voice turns would benefit from the
  streaming endpoint.

This is a 10-clip synthetic sample, so these are observations, not benchmarks.

---

## 8. Tests

**Unit tests** (offline, mocked Sonex responses):

```powershell
pytest                                   # whole suite; integration tests are excluded
pytest tests/test_valmiki_service.py -v  # request contract, parsing, every error path, log privacy
pytest tests/test_stt_experiments.py -v  # records, JSONL log, summaries, noise mixing
```

**Integration tests** (real API; spends about 5 s of STT and about 50 TTS characters):

```powershell
$env:RUN_SONEX_INTEGRATION = "1"         # bash: export RUN_SONEX_INTEGRATION=1
pytest -m integration -v
```

These tests:
- round-trip Pāṇini → Valmiki and require WER < 0.3,
- send silence and accept either empty text or a rejection, and
- check that an invalid key raises `ProviderAuthError`.

## Next steps

1. Record 20–50 real clips (several speakers, accents, microphones and noise types) and
   run them as a `real-v1` experiment.
2. Add script-insensitive scoring (transliterate Roman ↔ Devanagari before WER) plus
   Hindi normalization (nukta, numerals), and report it next to raw WER.
3. Improve Hinglish detection with a Devanagari English-loanword lexicon (*मीटिंग, ऑफिस,
   प्लान*).
4. Evaluate `wss://…/v1/transcribe/stream` for lower time-to-transcript in live turns.
