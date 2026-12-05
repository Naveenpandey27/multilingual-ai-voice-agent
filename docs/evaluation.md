# Evaluation framework

How to measure the voice agent's quality per language (English, Hindi, Hinglish) across
speech recognition (Valmiki), the LLM, speech synthesis (Pāṇini) and full voice turns.
Each run can be reproduced, and no number in it is invented.

> **No results are published here.** No benchmark has been run yet. The framework is
> tested offline with fake providers, and every report from such a run carries a
> "NOT A BENCHMARK" banner. Real numbers appear only after you run it with your own key.

## What is measured, and how

| Area | Measured automatically | Needs a human |
|---|---|---|
| STT | WER and CER at three normalization levels, per language, audio source, length and feature (numbers, technical terms, code-switching, names). Also: script mismatches, Hinglish English-word and Hindi-word recall, latency, real-time factor, substitution and deletion analysis, worst samples. | Checking that each reference matches its audio (`verify`) |
| LLM | Per scenario turn: reply language, sentence limit, no markdown or lists, expected keywords, asking a clarifying question when the request is ambiguous, admitting a limitation (for example no live data), latency, tokens. Also the scenario success rate. | Relevance, helpfulness (`human_ratings.csv`) |
| TTS | Latency, characters billed, audio duration, speaking rate (flags truncated or padded audio), whether a native-language voice was used, round-trip CER (Valmiki's transcript of Pāṇini's audio). | Pronunciation, naturalness (`human_ratings.csv`) |
| End-to-end | Completed/partial/failed counts, success and failure rates, total and per-stage latency (median, p90), errors by stage and code | Overall reply quality (`human_ratings.csv`) |
| Usage and cost | STT seconds, TTS characters and LLM tokens **as billed by the providers**. Cost is shown only where a price is published (`config/pricing.json`). | — |

The report keeps measured results (sections 1–5) apart from human ratings (section 6).
Human ratings appear only after someone fills in the ratings sheet.

## Dataset

- `evaluation/dataset/utterances.json` has 60 utterances, 20 each in English, Hindi and Hinglish (version and content fingerprint are stored with every run). Each has:
  - a `sample_id` (for example `hi-07`)
  - `language` and `category`
  - `features` (`numbers`, `technical`, `code_switch`, `names`)
  - the `reference`
- Hinglish samples have two references:
  - `reference`: romanized, as people type Hinglish
  - `reference_native`: Hindi words in Devanagari, English words in Latin, which is how Valmiki usually writes code-switched speech
- `evaluation/dataset/conversations.json` has 12 multi-turn LLM scenarios. They cover:
  - follow-ups
  - language switches
  - ambiguous questions
  - requests for live data
  - Hinglish
- One sample ID links the audio, the reference, the prediction and every metric:
  - `evaluation/audio/<id>.*` or `data/eval/audio/<id>.wav` plus `<id>.json`
  - one line per sample in `stt.jsonl`, `e2e.jsonl` and the CSVs

### Human-verified references

The reference texts were written for this dataset. A reference counts as verified only
after a person has listened to the audio and confirmed that it says exactly that text:

```bash
python -m scripts.evaluate verify --play --rater "your name"
```

Each confirmation is stored in `evaluation/dataset/verification.json` together with the
SHA-256 of the audio. If the audio is replaced, the confirmation becomes `stale`. Every
STT record and the report show how many references were verified (`reference_status`,
"Verified refs" column).

### Audio: your recordings vs synthetic audio

- **Human recordings (preferred).** Put your own recordings in
  `evaluation/audio/<sample_id>.wav` (also mp3/m4a/webm/ogg/flac). They take priority
  over synthetic audio for the same sample.
- **Synthetic audio.** `prepare-audio` creates the missing audio with Pāṇini, using the
  native voice for each language, as 16 kHz WAV. This is cheap and reproducible. It
  measures Valmiki on synthetic speech, which is cleaner than real users (no noise,
  accent or hesitation), so expect better scores than with real speech. Results are split
  by audio source so the two are never mixed silently.
- The same step also produces the TTS metrics for each sample.

## Normalization (and why)

WER and CER are reported at three levels, so you can see the effect of each choice
instead of having it hidden in one number:

| Level | What it does | Why |
|---|---|---|
| `raw` | Unicode NFC, removes zero-width characters (keeps ZWJ/ZWNJ), collapses whitespace | Shows the exact output |
| `standard` (headline) | `raw`, plus Latin case folding, removing punctuation including `।` `॥`, removing in-word hyphens and apostrophes, removing thousands separators | Punctuation and casing are formatting choices, not recognition errors |
| `lenient` | `standard`, plus removing the nukta (ज़→ज), chandrabindu→anusvara (माँ→मां), Devanagari digits→ASCII | Equally correct Hindi spellings; reported separately because it also hides some real errors |

What is **not** normalized, on purpose:

- **Script.** Devanagari Hindi and romanized Hindi are never transliterated into each
  other, because transliteration has no single correct answer and would make the
  scores mean something different.
  - For Hindi, a Roman transcript of a Devanagari reference counts as wrong and is
    tagged `script_mismatch`.
  - For Hinglish, the reference whose script matches the transcript is used: a
    Devanagari, mixed or Perso-Arabic transcript is compared with `reference_native`,
    and a Roman one with `reference`.
  - The report also gives WER over script-matched samples only, and the script-mismatch
    count, so a script problem is not hidden inside the word error rate.
- **Numbers vs number words** ("seven" / "7" / "सात"). Converting these reliably for
  Hindi is not possible. They are tagged `number_format` and shown in the error analysis.

**Impact.** On Hindi, the gap between `standard` and `lenient` is the share of errors
that are only spelling variants. On Hinglish, script choice is the biggest effect: a
romanized reference compared with a mixed-script transcript would score close to 100%
WER even when the recognition is perfect. That is why references are matched by
script and never transliterated.

## Running it

All commands run from the project root with the virtual environment active.
Commands marked **free** make no API calls.

```bash
python -m scripts.evaluate validate                   # free: dataset, audio, verification status
python -m scripts.evaluate plan all --limit 3         # free: ESTIMATED usage and cost
python -m scripts.evaluate prepare-audio --limit 3 --run-id pilot   # Pāṇini (paid)
python -m scripts.evaluate stt --limit 3 --run-id pilot             # Valmiki (paid)
python -m scripts.evaluate llm --limit 3 --run-id pilot             # LLM (paid unless LLM_PROVIDER=mock)
python -m scripts.evaluate e2e --limit 1 --run-id pilot             # STT + LLM + TTS (paid)
python -m scripts.evaluate report --run-id pilot      # free: CSV, JSON, charts, report.md
```

How the paid commands behave:

- Every paid command first prints its estimate and asks before spending. Use `--yes`
  to skip the question (for example in CI).
- Filters: `--languages hi hinglish`, `--samples hi-01 hg-05`, `--scenarios c01 c04`.
- Reusing a `--run-id` adds stages to the same run.
- Evaluation uses fresh in-memory conversations and a log local to the run, so it never
  touches the app's conversation database.

### Cost

These are the estimates from `plan` for the current dataset. Real usage is recorded
per call during the run.

| Scope | STT seconds | TTS chars | LLM tokens (in/out) | TTS cost |
|---|---|---|---|---|
| Pilot (`--limit 3`, all stages) | ≈ 49 | ≈ 1,900 | ≈ 5,600 / 900 | ≈ $0.06 |
| Full (60 utterances, 12 scenarios, 60 e2e turns) | ≈ 400 | ≈ 13,400 | ≈ 29,000 / 4,700 | ≈ $0.42 |

- STT and LLM prices are not published in the API reference. Their cost stays empty until
  you add your prices to `config/pricing.json`.
- Durations are estimated from text length until the audio exists. After
  `prepare-audio`, `plan` reads the real WAV durations.
- Free credits run out before the wallet is used. Start with the pilot.

## Outputs

Each run writes `data/eval/runs/<run_id>/` with:

- `manifest.json`: dataset name, version and fingerprint; providers and model; stages run and their outcomes
- `tts.jsonl`, `stt.jsonl`, `llm.jsonl`, `e2e.jsonl`: one record per call (the raw JSON experiment logs), plus `pipeline.jsonl`
- `human_ratings.csv`: a template to fill in, 1–5 for relevance, helpfulness, pronunciation and naturalness
- `report/`:
  - `stt_results.csv`, `llm_results.csv`, `tts_results.csv`, `e2e_results.csv` (UTF-8 with BOM, so Excel shows Devanagari correctly)
  - `summary.json`: all statistics, per language, plus error analysis and usage
  - `stt_error_rates_by_language.png`, `latency_by_language.png` (bar = median, tick = p90), `e2e_stage_breakdown.png`
  - `report.md`: the readable report. Every chart's numbers also appear in its tables.

A failed call is recorded as an error, with no latency and no score. It is never
skipped and never filled in.

## Limits of this evaluation

- 20 utterances per language is enough to show large differences and failure modes,
  not small ones. Read the per-sample CSV before drawing conclusions from a difference
  of a few points.
- Results on synthetic audio do not predict accuracy on real users. Record at least
  part of the set yourself, including noise and different speaking speeds.
- The LLM checks are objective but narrow: keyword and format checks cannot judge
  whether an answer is good. Use human ratings for that.
- Latency includes your network and the provider's load at that moment. Compare runs
  made under similar conditions.
