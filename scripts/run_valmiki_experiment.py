"""Run a Valmiki speech-to-text experiment over a manifest of recordings.

The manifest is a CSV with columns::

    path,category,expected_language,reference_text,tags,notes

``path`` is relative to the manifest file. ``category`` is one of english, hindi,
hinglish, code_switching, short, long, noisy, accent, speed, other. ``expected_language``
is hi | en | hinglish (or blank). ``reference_text`` is what was actually said (blank if
unknown, in which case WER/CER are skipped). ``tags`` is comma-separated.

Every clip becomes one structured record appended to the experiment log (default
``data/experiments/valmiki_stt.jsonl``), followed by a summary table.

Usage::

    python -m scripts.run_valmiki_experiment data/corpus/synthetic/manifest.csv
    python -m scripts.run_valmiki_experiment my_recordings/manifest.csv --experiment real-v1
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

from app.audio.validation import validate_audio
from app.core.config import Settings
from app.core.errors import AudioValidationError, ProviderAuthError, ProviderQuotaError
from app.core.logging import configure_logging
from app.evaluation.experiments import ExperimentLog, ExperimentSummary, TestCategory, summarize
from app.evaluation.stt_experiment import SttExperimentRunner
from app.language.detector import Language
from app.services.http import RetryPolicy, build_http_client
from app.services.stt.valmiki import ValmikiService


def _fmt(value: float | None, pattern: str = "{:.3f}") -> str:
    return "-" if value is None else pattern.format(value)


def print_summary(summary: ExperimentSummary) -> None:
    header = f"{'category':<15}{'n':>4}{'err':>5}{'WER':>8}{'CER':>8}{'lang✓':>8}{'p50 ms':>9}{'p95 ms':>9}{'RTF':>7}"
    print("\n" + header + "\n" + "-" * len(header))
    rows = [*summary.by_category.items(), ("OVERALL", summary.overall)]
    for name, g in rows:
        print(
            f"{name:<15}{g.records:>4}{g.errors:>5}{_fmt(g.mean_wer):>8}{_fmt(g.mean_cer):>8}"
            f"{_fmt(g.language_accuracy, '{:.0%}'):>8}{_fmt(g.latency_p50_ms, '{:.0f}'):>9}"
            f"{_fmt(g.latency_p95_ms, '{:.0f}'):>9}{_fmt(g.mean_real_time_factor, '{:.2f}'):>7}"
        )
    print(f"\nAudio transcribed: {summary.overall.audio_seconds:.1f}s, "
          f"billed: {summary.overall.seconds_billed:.1f}s")


async def run(args: argparse.Namespace) -> int:
    settings = Settings()
    configure_logging("WARNING")
    if settings.sonex_api_key is None:
        print("SONEX_API_KEY is not set (.env).", file=sys.stderr)
        return 2

    manifest = Path(args.manifest)
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[: args.limit]

    log = ExperimentLog(args.log or settings.stt_experiment_log_path)
    client = build_http_client(base_url=settings.sonex_base_url, api_key=settings.sonex_api_key,
                               timeout_seconds=settings.sonex_timeout_seconds)
    stt = ValmikiService(client, retry_policy=RetryPolicy(max_retries=settings.sonex_max_retries))
    runner = SttExperimentRunner(stt, log, experiment=args.experiment)
    records = []
    try:
        for index, row in enumerate(rows, 1):
            path = manifest.parent / row["path"]
            try:
                audio = validate_audio(path.read_bytes(), filename=path.name,
                                       max_bytes=settings.max_audio_bytes,
                                       max_seconds=settings.max_audio_seconds)
            except (OSError, AudioValidationError) as exc:
                print(f"[{index}/{len(rows)}] SKIP {row['path']}: {exc}")
                continue
            try:
                record = await runner.run(
                    audio,
                    category=TestCategory(row.get("category") or "other"),
                    reference_text=row.get("reference_text") or None,
                    expected_language=Language(row["expected_language"]) if row.get("expected_language") else None,
                    tags=(row.get("tags") or "").split(","),
                    notes=row.get("notes") or None,
                )
            except (ProviderAuthError, ProviderQuotaError) as exc:
                print(f"Stopping: {exc.message}", file=sys.stderr)
                return 1
            records.append(record)
            if record.status == "ok":
                acc = f" WER={record.accuracy.wer:.2f} CER={record.accuracy.cer:.2f}" if record.accuracy else ""
                print(f"[{index}/{len(rows)}] {row['path']:<34} {record.latency.api_ms:>6.0f} ms "
                      f"lang={record.language.detected:<8}{acc}")
                print(f"      → {record.transcription.text}")
            else:
                print(f"[{index}/{len(rows)}] {row['path']:<34} ERROR {record.error.code}: {record.error.message}")
            await asyncio.sleep(args.delay)  # stay under the 5 req/s burst limit
    finally:
        await client.aclose()

    if records:
        print_summary(summarize(records))
    print(f"Records appended to {log.path}")
    return 0


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Devanagari on Windows consoles
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", help="CSV manifest of recordings")
    parser.add_argument("--experiment", default="valmiki-stt", help="Experiment name stored on each record")
    parser.add_argument("--log", help="Experiment log path (default from settings)")
    parser.add_argument("--limit", type=int, help="Only run the first N rows")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between requests")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
