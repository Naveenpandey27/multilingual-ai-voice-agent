"""Generate a labelled synthetic test corpus for Valmiki using Sonex Pāṇini TTS.

Every clip has a known reference transcript, so WER/CER can be computed without manual
transcription. Variants cover background noise (mixed in locally at a fixed SNR),
speaking speed (Pāṇini ``speed``) and accent/voice (each English platform voice).

Synthetic speech is cleaner and more regular than real speech, so treat results as an
optimistic baseline. Add real recordings to the manifest for a realistic picture
(see docs/valmiki-stt.md).

Usage (from the project root, with SONEX_API_KEY in .env)::

    python -m scripts.generate_synthetic_corpus                 # all cases
    python -m scripts.generate_synthetic_corpus --only english_01 hindi_01
    python -m scripts.generate_synthetic_corpus --dry-run       # show plan and char count

Cost: Pāṇini bills per character of input text; ``--dry-run`` prints the total first.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import Settings
from app.evaluation.audio_tools import add_white_noise, concatenate_wavs
from app.services.http import RetryPolicy, build_http_client
from app.services.tts.base import VoiceInfo
from app.services.tts.panini import PaniniTTSService

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "experiments" / "test_cases.json"
DEFAULT_OUT = ROOT / "data" / "corpus" / "synthetic"
SAMPLE_RATE = 16000  # Sonex recommends 16 kHz for speech-recognition pipelines
MANIFEST_FIELDS = ["path", "category", "expected_language", "reference_text", "tags", "notes"]


@dataclass
class ClipPlan:
    clip_id: str
    category: str
    expected_language: str
    text: str
    voice: VoiceInfo | None
    speed: float = 1.0
    snr_db: float | None = None
    source_clip: str | None = None  # noisy variants reuse an already-synthesized clip
    base_case: str = ""  # catalog case this clip derives from
    tags: list[str] = field(default_factory=list)


def pick_voices(voices: list[VoiceInfo]) -> dict[str, list[VoiceInfo]]:
    """Platform voices grouped by language, alternating genders for variety."""
    groups: dict[str, list[VoiceInfo]] = {"hindi": [], "english": []}
    for voice in voices:
        if voice.type != "platform" or not voice.language:
            continue
        key = voice.language.strip().lower()
        if key in groups:
            groups[key].append(voice)
    for key, group in groups.items():
        females = [v for v in group if v.gender == "female"]
        others = [v for v in group if v.gender != "female"]
        interleaved = [v for pair in zip(females, others, strict=False) for v in pair]
        groups[key] = interleaved + females[len(others):] + others[len(females):]
    return groups


def build_plan(catalog: dict, voices: dict[str, list[VoiceInfo]], only: set[str] | None) -> list[ClipPlan]:
    cases = {c["id"]: c for c in catalog["cases"]}
    plan: list[ClipPlan] = []

    def voice_for(case: dict, index: int = 0) -> VoiceInfo | None:
        group = voices.get(case["voice"], [])
        return group[index % len(group)] if group else None

    def voice_tags(voice: VoiceInfo | None) -> list[str]:
        if voice is None:
            return ["voice:default"]
        tags = [f"voice:{voice.name}"]
        if voice.gender:
            tags.append(f"gender:{voice.gender}")
        return tags

    for i, case in enumerate(catalog["cases"]):
        voice = voice_for(case, i)
        plan.append(ClipPlan(case["id"], case["category"], case["expected_language"], case["text"],
                             voice, base_case=case["id"], tags=["synthetic", *voice_tags(voice)]))

    variants = catalog.get("variants", {})
    noisy = variants.get("noisy", {})
    for case_id in noisy.get("cases", []):
        base = next(p for p in plan if p.clip_id == case_id)
        for snr in noisy.get("snr_db", []):
            plan.append(ClipPlan(f"{case_id}_noise{snr}db", "noisy", base.expected_language, base.text,
                                 base.voice, snr_db=snr, source_clip=case_id, base_case=case_id,
                                 tags=[*base.tags, f"snr:{snr}db", f"lang:{cases[case_id]['category']}"]))

    speed = variants.get("speed", {})
    for case_id in speed.get("cases", []):
        base = next(p for p in plan if p.clip_id == case_id)
        for value in speed.get("speeds", []):
            plan.append(ClipPlan(f"{case_id}_speed{value}", "speed", base.expected_language, base.text,
                                 base.voice, speed=value, base_case=case_id,
                                 tags=[*base.tags, f"speed:{value}", f"lang:{cases[case_id]['category']}"]))

    accent = variants.get("accent", {})
    for case_id in accent.get("cases", []):
        case = cases[case_id]
        for voice in voices.get(case["voice"], [])[: accent.get("max_voices", 4)]:
            accent_tags = [f"accent:{t}" for t in voice.tags]
            plan.append(ClipPlan(f"{case_id}_voice_{voice.id}", "accent", case["expected_language"],
                                 case["text"], voice, base_case=case_id,
                                 tags=["synthetic", *voice_tags(voice), *accent_tags]))

    if only:
        # Selecting a case selects its variants; noisy variants also need their source.
        plan = [p for p in plan if p.base_case in only or p.clip_id in only]
    return plan


async def generate(args: argparse.Namespace) -> int:
    settings = Settings()
    if settings.sonex_api_key is None:
        print("SONEX_API_KEY is not set (.env).", file=sys.stderr)
        return 2
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    out_dir = Path(args.out)

    client = build_http_client(base_url=settings.sonex_base_url, api_key=settings.sonex_api_key,
                               timeout_seconds=max(60.0, settings.sonex_timeout_seconds))
    policy = RetryPolicy(max_retries=settings.sonex_max_retries)
    try:
        lister = PaniniTTSService(client, retry_policy=policy)
        voices = pick_voices(await lister.list_voices())
        plan = build_plan(catalog, voices, set(args.only) if args.only else None)

        billable = sum(len(p.text) for p in plan if p.snr_db is None)
        print(f"{len(plan)} clips planned, {billable} characters to synthesize "
              f"(noise variants are mixed locally and cost nothing).")
        for p in plan:
            voice = p.voice.name if p.voice else "default"
            extra = f" snr={p.snr_db}dB" if p.snr_db is not None else (f" speed={p.speed}" if p.speed != 1 else "")
            print(f"  {p.clip_id:<34} {p.category:<15} voice={voice}{extra}")
        if args.dry_run:
            return 0

        out_dir.mkdir(parents=True, exist_ok=True)
        synthesized: dict[str, bytes] = {}
        rows = []
        for p in plan:
            if p.snr_db is not None:
                audio = add_white_noise(synthesized[p.source_clip], p.snr_db, seed=zlib.crc32(p.clip_id.encode()))
            else:
                tts = PaniniTTSService(client, output_format="wav", sample_rate=SAMPLE_RATE,
                                     speed=p.speed, retry_policy=policy)
                result = await tts.synthesize(p.text, voice_id=p.voice.id if p.voice else None)
                audio = result.audio
                if result.voice_fallback:
                    p.tags.append("voice:fallback")
            synthesized[p.clip_id] = audio
            (out_dir / f"{p.clip_id}.wav").write_bytes(audio)
            rows.append({
                "path": f"{p.clip_id}.wav",
                "category": p.category,
                "expected_language": p.expected_language,
                "reference_text": p.text,
                "tags": ",".join(p.tags),
                "notes": "Synthetic (Sonex Panini TTS)",
            })
            print(f"  wrote {p.clip_id}.wav ({len(audio) / 1024:.0f} KB)")
            await asyncio.sleep(0.25)  # stay well under the 5 req/s burst limit

        manifest = out_dir / "manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Manifest: {manifest}")
        return 0
    finally:
        await client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only", nargs="*", help="Case IDs to generate (with their variants)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without calling TTS")
    sys.exit(asyncio.run(generate(parser.parse_args())))


if __name__ == "__main__":
    main()
