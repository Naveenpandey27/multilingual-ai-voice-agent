# Experiment results schema

Every measured result in this project is written as JSON, one object per line (JSON
Lines), or as one JSON file per run. This page describes each record. The exact,
machine-readable definitions are the JSON Schemas in [schemas/](schemas/).

- **Generated, not hand-written.** The schemas come from the Pydantic models that write
  the records: `python -m scripts.export_schemas`. `tests/test_schemas.py` fails if a
  schema file no longer matches its model.
- **Measured, never filled in.** A failed call is stored as an error, with no latency
  and no score. Nothing is estimated after the fact.
- **No audio, no secrets.** Records hold sizes, hashes, timings, languages, usage and
  errors. Pipeline records hold no transcript or reply text. The audio itself is never
  stored in a record.

| Record | JSON Schema | Written to | Written by |
|---|---|---|---|
| Pipeline turn | [pipeline_turn.schema.json](schemas/pipeline_turn.schema.json) | `PIPELINE_LOG_PATH` (default `data/pipeline/turns.jsonl`) | every `/voice-turn` and `/chat` request |
| Valmiki experiment record | [valmiki_experiment_record.schema.json](schemas/valmiki_experiment_record.schema.json) | `STT_EXPERIMENT_LOG_PATH` (default `data/experiments/valmiki_stt.jsonl`) | `POST /api/v1/experiments/valmiki`, `scripts/run_valmiki_experiment.py` |
| Evaluation run manifest | [eval_manifest.schema.json](schemas/eval_manifest.schema.json) | `data/eval/runs/<run_id>/manifest.json` | `scripts/evaluate.py` |
| Evaluation STT record | [eval_stt_record.schema.json](schemas/eval_stt_record.schema.json) | `data/eval/runs/<run_id>/stt.jsonl` | `scripts/evaluate.py stt` |
| Evaluation LLM record | [eval_llm_record.schema.json](schemas/eval_llm_record.schema.json) | `data/eval/runs/<run_id>/llm.jsonl` | `scripts/evaluate.py llm` |
| Evaluation TTS record | [eval_tts_record.schema.json](schemas/eval_tts_record.schema.json) | `data/eval/runs/<run_id>/tts.jsonl` | `scripts/evaluate.py prepare-audio` |
| Evaluation end-to-end record | [eval_e2e_record.schema.json](schemas/eval_e2e_record.schema.json) | `data/eval/runs/<run_id>/e2e.jsonl` | `scripts/evaluate.py e2e` |

All of `data/` is git-ignored. Results stay on your machine unless you publish them.

---

## 1. Pipeline turn (`PipelineMetadata`)

One record for every turn. The same object is returned as `metadata` in each
`/voice-turn` and `/chat` response.

| Field | Type | Meaning |
|---|---|---|
| `record_id`, `request_id`, `conversation_id` | string | Identifiers. `request_id` matches the `X-Request-ID` header and the log lines. |
| `created_at` | ISO 8601 UTC | When the turn finished |
| `source` | `voice` \| `text` | Spoken or typed turn |
| `status` | `completed` \| `partial` \| `failed` | `partial`: reply text but no audio. `failed`: no reply (the transcript is kept). |
| `processing` | `upload_and_wait` | Always this value: the stages run one after another, not as a real-time stream |
| `stages.<name>` | object | For `validation`, `transcription`, `llm` and `tts`: `status` (`ok`/`error`/`skipped`), `latency_ms` (in this backend), `provider_latency_ms` (the provider's successful request), `attempts` |
| `total_ms` | number | Wall-clock time of the whole turn |
| `language` | object | `utterance` (what the user spoke), `reply`, `source` (why that reply language), `script`, `provider_reported` (Valmiki reports none), `reply_consistent`, `notes` |
| `input_audio_seconds`, `output_audio_seconds` | number \| null | Audio durations. Output duration is known for WAV only. |
| `transcript_chars`, `reply_chars` | integer \| null | Lengths only; the text is not stored |
| `usage` | object | As billed by the providers: `stt_seconds_billed`, `llm_prompt_tokens`, `llm_completion_tokens`, `llm_total_tokens`, `tts_chars_billed`, `llm_escalation_tokens` (tokens the main model used before handing over to web search) |
| `providers` | object | Provider, model and request ID per stage; `stt_converted_from` (original format, if the upload was converted to WAV); `llm_route` (`primary` or `web_search`) and `llm_route_reason` |
| `errors` | array | `stage`, `code`, `message`, `provider`, `upstream_status`, `retryable` |

Example: [examples/pipeline_turn.example.json](schemas/examples/pipeline_turn.example.json),
a real record from a live Hindi voice turn (Valmiki → Vyas → Pāṇini) on 2026-12-04.
It was written before web search existed, so it has no `llm_route` fields; missing
optional fields read as `null`.

## 2. Valmiki experiment record (`SttExperimentRecord`)

One record for each transcription attempt in an STT experiment.

| Field | Meaning |
|---|---|
| `experiment`, `category`, `tags`, `notes` | Your labels. `category` is one of the test categories (`hindi`, `english`, `hinglish`, `code_switching`, `noisy`, `short`, …). |
| `status` | `ok` or `error` |
| `audio` | `filename`, `format`, `size_bytes`, `sha256` (fingerprint; the audio is not stored), `local_duration_seconds` |
| `reference_text` | What was actually said, if you provided it |
| `transcription` | `text`, `speech_detected`, `model`, `provider`, `request_id`, `duration_seconds`, `seconds_billed`, `provider_metadata` (unknown fields, verbatim) |
| `language` | `detected`, `confidence`, `source` (`heuristic`: Valmiki returns no language), `expected`, `matches_expected`, `devanagari_ratio`, `romanized_hindi_ratio` |
| `accuracy` | `wer`, `cer` against `reference_text` (only when a reference was given) |
| `latency` | `api_ms`, `total_ms` (with retries), `attempts`, `real_time_factor` (`api_ms` ÷ audio duration) |
| `error` | `code`, `message`, `upstream_status` |

Example: [examples/valmiki_experiment_record.example.json](schemas/examples/valmiki_experiment_record.example.json),
a real record from the live sample run on 2026-12-04. The audio was a synthetic
Pāṇini clip, not a person's voice.

## 3. Evaluation run (`data/eval/runs/<run_id>/`)

Written by `scripts/evaluate.py`. See [evaluation.md](evaluation.md) for how to run it.

- **`manifest.json` (`RunManifest`).** Contains `run_id`, `created_at`, `dataset` (name,
  version, fingerprint), `providers`, `stages` (per stage: when it finished and its
  outcome) and `notes`.
- **`stt.jsonl` (`SttRecord`).** One line per sample:
  - The sample: `sample_id`, `language`, `category`, `features`, `length_bucket`,
    `audio_kind` (`human_recording` or `panini_synthetic`), `audio_voice`, `audio_seconds`,
    `reference_status`.
  - The result: `prediction`, `detected_language`, and `score` (WER and CER at three
    normalization levels, script match, alignment, error tags).
  - Timing and billing: latency, attempts, `seconds_billed`, provider, model,
    `request_id`, `error`.
- **`llm.jsonl` (`LlmRecord`).** One line per scenario turn:
  - The turn: `scenario_id`, `turn_index`, `user`, `reply`, `raw_reply`.
  - Language: `expected_language`, `decided_language`, `reply_language_detected`.
  - `checks`: named pass/fail checks such as language, sentence limit, no markdown and
    keywords.
  - Usage and output: latency, token counts, `finish_reason`, `formatting_changes`,
    `sentences`, provider, model, `error`.
- **`tts.jsonl` (`TtsRecord`).** One line per synthesized sample: `chars`, the voice,
  `latency_ms`, `attempts`, `chars_billed`, `duration_seconds`,
  `spoken_chars_per_second`, provider, `error`.
- **`e2e.jsonl` (`E2ERecord`).** One line per full voice turn: `transcript`, `reply`,
  and the complete `pipeline` record (section 1), or an `error`.

`python -m scripts.evaluate report --run-id <id>` turns these files into
`report/summary.json`, per-stage CSVs, charts and `report/report.md`.

**No live evaluation run has been published yet**, so there is no example of these
four files. The test suite (`tests/test_evaluation.py`) creates them with fake
providers. A report from a mock run carries a "NOT A BENCHMARK" banner.
