"""Evaluation CLI: STT, LLM, TTS and end-to-end, per language, with reproducible runs.

Every command that calls a paid API prints an ESTIMATE of the usage first and asks
before spending (``--yes`` skips the question). Nothing is sent to Sonex by
``validate``, ``plan``, ``report`` or ``verify``.

    python -m scripts.evaluate validate
    python -m scripts.evaluate plan all --limit 5
    python -m scripts.evaluate prepare-audio --languages hi --limit 5 --run-id pilot
    python -m scripts.evaluate stt --limit 5 --run-id pilot
    python -m scripts.evaluate llm --limit 3 --run-id pilot
    python -m scripts.evaluate e2e --limit 2 --run-id pilot
    python -m scripts.evaluate report --run-id pilot
    python -m scripts.evaluate verify          # listen to audio, confirm the references

See docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections import Counter
from pathlib import Path

from app.container import build_container
from app.core.config import Settings
from app.core.logging import configure_logging
from app.evaluation.cost import estimate
from app.evaluation.dataset import (
    VerificationLog,
    Verification,
    find_audio,
    load_scenarios,
    load_utterances,
    sha256_file,
)
from app.evaluation.report import build_report
from app.evaluation.runner import RUNS_DIR, EvaluationRun, evaluate_e2e, evaluate_llm, evaluate_stt, prepare_audio

PAID_STAGES = ("prepare-audio", "stt", "llm", "e2e")


def _select(args: argparse.Namespace):
    utterances = load_utterances()
    samples = utterances.select(languages=args.languages, limit_per_language=args.limit, sample_ids=args.samples)
    scenarios = load_scenarios().select(limit=args.limit, scenario_ids=args.scenarios)
    return utterances, samples, scenarios


def _confirm(stages: list[str], args: argparse.Namespace, samples, scenarios) -> bool:
    plan = estimate(stages, samples, scenarios, overwrite_audio=getattr(args, "overwrite", False))
    print(plan.render())
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Not confirmed (no terminal). Re-run with --yes to spend credits.")
        return False
    return input("\nThis spends API credits. Continue? [y/N] ").strip().lower() in ("y", "yes")


def _settings(run: EvaluationRun) -> Settings:
    # Fresh in-memory conversations and a run-local pipeline log: evaluation never
    # touches the app's own conversation database or logs.
    return Settings(conversation_backend="memory", pipeline_log_path=str(run.dir / "pipeline.jsonl"))


async def _run_stage(stage: str, args: argparse.Namespace) -> int:
    utterances, samples, scenarios = _select(args)
    if not _confirm([stage], args, samples, scenarios):
        return 1
    run = EvaluationRun(args.run_id, root=args.runs_dir)
    settings = _settings(run)
    container = build_container(settings)
    agent = container.agent
    run.update_manifest(
        dataset={"name": utterances.name, "version": utterances.version, "fingerprint": utterances.fingerprint()},
        providers={
            "stt": agent.stt.name if agent.stt else None,
            "tts": agent.tts.name if agent.tts else None,
            "llm": f"{agent.llm.name}:{settings.llm_model}" if agent.llm and settings.llm_provider != "mock" else (agent.llm.name if agent.llm else None),
        },
    )
    try:
        if stage == "prepare-audio":
            records = await prepare_audio(agent, run, samples, overwrite=args.overwrite)
            outcome = Counter(r.status for r in records)
        elif stage == "stt":
            if agent.stt is None:
                print("SONEX_API_KEY is not set: speech-to-text is unavailable.")
                return 1
            outcome = Counter(r.status for r in await evaluate_stt(agent, run, samples))
        elif stage == "llm":
            if agent.llm is None:
                print("No language model configured (LLM_PROVIDER / keys).")
                return 1
            outcome = Counter(r.status for r in await evaluate_llm(agent.conversations, run, scenarios))
        else:
            outcome = Counter(r.status for r in await evaluate_e2e(agent, run, samples))
    finally:
        await container.stop()
        await container.aclose()
    run.record_stage(stage, outcome=dict(outcome), samples=len(samples), scenarios=len(scenarios) if stage == "llm" else 0)
    print(f"\n{stage}: {dict(outcome)} → {run.dir}")
    print(f"Next: python -m scripts.evaluate report --run-id {run.run_id}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    utterances, samples, scenarios = _select(args)
    log = VerificationLog.load()
    per_language = Counter(u.language for u in utterances.utterances)
    print(f"{utterances.name} v{utterances.version} fingerprint {utterances.fingerprint()}: {dict(per_language)}")
    print(f"Scenarios: {len(load_scenarios().scenarios)}")
    statuses: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for u in utterances.utterances:
        source = find_audio(u.sample_id)
        kinds[source.kind if source else "missing"] += 1
        statuses[log.status(u.sample_id, source.sha256 if source else None)] += 1
    print(f"Audio: {dict(kinds)}")
    print(f"Reference verification: {dict(statuses)}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    _, samples, scenarios = _select(args)
    stages = list(PAID_STAGES) if args.stage == "all" else [args.stage]
    print(estimate(stages, samples, scenarios).render())
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = args.runs_dir / args.run_id
    if not run_dir.is_dir():
        print(f"No run at {run_dir}.")
        return 1
    out = asyncio.run(build_report(EvaluationRun(args.run_id, root=args.runs_dir)))
    print(f"Report: {out / 'report.md'}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Listen to each sample and confirm the audio says exactly the reference."""
    _, samples, _ = _select(args)
    log = VerificationLog.load()
    who = args.rater or os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"
    for sample in samples:
        source = find_audio(sample.sample_id)
        if source is None or (log.status(sample.sample_id, source.sha256) in ("verified", "rejected") and not args.redo):
            continue
        print(f"\n[{sample.sample_id}] {source.kind}: {source.path}")
        print(f"  reference: {sample.reference}")
        if sample.reference_native:
            print(f"  native:    {sample.reference_native}")
        if args.play and hasattr(os, "startfile"):
            os.startfile(source.path)  # noqa: S606 - opens the user's own audio player
        answer = input("  Does the audio say exactly this? [y]es / [n]o / [s]kip / [q]uit: ").strip().lower()
        if answer == "q":
            break
        if answer in ("y", "n"):
            note = input("  note (optional): ").strip() if answer == "n" else ""
            log.entries[sample.sample_id] = Verification(
                status="verified" if answer == "y" else "rejected",
                audio_sha256=sha256_file(Path(source.path)), verified_by=who, notes=note,
            )
            log.save()
    print(f"Saved verification for {sum(1 for _ in log.entries)} samples.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--languages", nargs="+", choices=["en", "hi", "hinglish"], help="Only these languages")
    common.add_argument("--limit", type=int, help="First N utterances per language (or N scenarios)")
    common.add_argument("--samples", nargs="+", help="Only these sample IDs")
    common.add_argument("--scenarios", nargs="+", help="Only these scenario IDs")
    common.add_argument("--runs-dir", type=Path, default=RUNS_DIR)

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", parents=[common], help="Check the dataset, audio and verification (free)")
    plan = sub.add_parser("plan", parents=[common], help="Estimate usage before a paid run (free)")
    plan.add_argument("stage", choices=[*PAID_STAGES, "all"])
    for stage, text in (
        ("prepare-audio", "Synthesize missing sample audio with Pāṇini; records TTS metrics (paid)"),
        ("stt", "Transcribe sample audio with Valmiki and score it (paid)"),
        ("llm", "Play the conversation scenarios through the LLM (paid unless LLM_PROVIDER=mock)"),
        ("e2e", "Full voice turns: STT → LLM → TTS (paid)"),
    ):
        p = sub.add_parser(stage, parents=[common], help=text)
        p.add_argument("--run-id", help="Run folder name (default: timestamp); reuse it to add stages")
        p.add_argument("--yes", action="store_true", help="Do not ask before spending credits")
        if stage == "prepare-audio":
            p.add_argument("--overwrite", action="store_true", help="Regenerate audio that already exists")
    report = sub.add_parser("report", parents=[common], help="CSV, JSON summary, charts and report.md (free)")
    report.add_argument("--run-id", required=True)
    verify = sub.add_parser("verify", parents=[common], help="Listen and confirm references (free)")
    verify.add_argument("--rater", help="Your name, stored with each verification")
    verify.add_argument("--play", action="store_true", help="Open each file in the default audio player")
    verify.add_argument("--redo", action="store_true", help="Ask again for samples already verified")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    args = build_parser().parse_args(argv)
    if args.command in PAID_STAGES:
        return asyncio.run(_run_stage(args.command, args))
    return {"validate": cmd_validate, "plan": cmd_plan, "report": cmd_report, "verify": cmd_verify}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
