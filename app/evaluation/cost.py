"""Estimate how much of the Sonex balance an evaluation run would use, *before* running it.

Estimates are deliberately labelled as such and are never written into results: the
report only uses usage the providers actually returned.
"""

from __future__ import annotations

import contextlib
import json
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.evaluation.dataset import Scenario, Utterance, find_audio

# Assumptions for samples that do not have audio yet. Printed with every plan.
SPOKEN_CHARS_PER_SECOND = 13.0  # typical Pāṇini rate measured during the TTS integration
TYPICAL_REPLY_CHARS = 180  # short spoken replies (the system prompt asks for 1-3 sentences)
CHARS_PER_TOKEN = 3.0  # rough; Devanagari tokenizes worse than English
SYSTEM_PROMPT_TOKENS = 350


class StageEstimate(BaseModel):
    stage: str
    calls: int = 0
    stt_seconds: float = 0.0
    tts_chars: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    notes: list[str] = Field(default_factory=list)


class CostPlan(BaseModel):
    stages: list[StageEstimate]
    assumptions: dict[str, float | int]
    prices: dict[str, Any]

    @property
    def totals(self) -> StageEstimate:
        total = StageEstimate(stage="total")
        for s in self.stages:
            total.calls += s.calls
            total.stt_seconds += s.stt_seconds
            total.tts_chars += s.tts_chars
            total.llm_input_tokens += s.llm_input_tokens
            total.llm_output_tokens += s.llm_output_tokens
        total.stt_seconds = round(total.stt_seconds, 1)
        return total

    def cost(self) -> dict[str, float | None]:
        t = self.totals
        stt = self.prices.get("stt", {}).get("price_per_unit")
        tts = self.prices.get("tts", {}).get("price_per_unit")
        llm = self.prices.get("llm", {})
        pin, pout = llm.get("price_per_input_token"), llm.get("price_per_output_token")
        return {
            "stt": round(t.stt_seconds * stt, 4) if stt is not None else None,
            "tts": round(t.tts_chars * tts, 4) if tts is not None else None,
            "llm": round(t.llm_input_tokens * pin + t.llm_output_tokens * pout, 4) if pin is not None and pout is not None else None,
        }

    def render(self) -> str:
        lines = ["ESTIMATED usage (not measured):", f"{'stage':<14}{'calls':>6}{'STT s':>9}{'TTS chars':>11}{'LLM in tok':>12}{'LLM out tok':>13}"]
        for s in [*self.stages, self.totals]:
            lines.append(f"{s.stage:<14}{s.calls:>6}{s.stt_seconds:>9.1f}{s.tts_chars:>11}{s.llm_input_tokens:>12}{s.llm_output_tokens:>13}")
        cost = self.cost()
        lines.append(
            "Estimated cost: "
            + ", ".join(f"{k.upper()} {'$%.4f' % v if v is not None else 'price not published'}" for k, v in cost.items())
        )
        for s in self.stages:
            lines += [f"  note ({s.stage}): {n}" for n in s.notes]
        lines.append("Assumptions: " + ", ".join(f"{k}={v}" for k, v in self.assumptions.items()))
        return "\n".join(lines)


def audio_seconds(path: Path) -> float | None:
    """Duration of a WAV file from its header; ``None`` for other formats."""
    if path.suffix.lower() != ".wav":
        return None
    with contextlib.suppress(wave.Error, OSError, EOFError), wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())
    return None


def _speech_seconds(sample: Utterance, synthetic_dir: Path | None) -> tuple[float, bool]:
    """(seconds, measured): real duration if the audio exists, otherwise an estimate."""
    source = find_audio(sample.sample_id, **({"synthetic_dir": synthetic_dir} if synthetic_dir else {}))
    if source is not None and (seconds := audio_seconds(Path(source.path))) is not None:
        return seconds, True
    return len(sample.reference) / SPOKEN_CHARS_PER_SECOND, False


def _turn_tokens(user_chars: int, history_chars: int) -> tuple[int, int]:
    tokens_in = SYSTEM_PROMPT_TOKENS + int((user_chars + history_chars) / CHARS_PER_TOKEN)
    return tokens_in, int(TYPICAL_REPLY_CHARS / CHARS_PER_TOKEN)


def estimate(
    stages: Sequence[str],
    samples: Sequence[Utterance],
    scenarios: Sequence[Scenario],
    *,
    pricing_path: Path = Path("config/pricing.json"),
    synthetic_dir: Path | None = None,
    overwrite_audio: bool = False,
) -> CostPlan:
    out: list[StageEstimate] = []
    for stage in stages:
        est = StageEstimate(stage=stage)
        if stage == "prepare-audio":
            todo = [s for s in samples if overwrite_audio or find_audio(s.sample_id, **({"synthetic_dir": synthetic_dir} if synthetic_dir else {})) is None]
            est.calls, est.tts_chars = len(todo), sum(len(s.reference) for s in todo)
            if len(todo) < len(samples):
                est.notes.append(f"{len(samples) - len(todo)} samples already have audio and are skipped")
        elif stage in ("stt", "e2e"):
            durations = [_speech_seconds(s, synthetic_dir) for s in samples]
            est.calls = len(samples)
            est.stt_seconds = round(sum(d for d, _ in durations), 1)
            if guessed := sum(not m for _, m in durations):
                est.notes.append(f"{guessed} samples have no WAV audio yet; their duration is estimated from text length")
            if stage == "e2e":
                for s in samples:
                    tin, tout = _turn_tokens(len(s.reference), 0)
                    est.llm_input_tokens += tin
                    est.llm_output_tokens += tout
                est.tts_chars = TYPICAL_REPLY_CHARS * len(samples)
                est.notes.append("e2e reply length is a guess; each turn also bills STT, LLM and TTS")
        elif stage == "llm":
            for scenario in scenarios:
                history = 0
                for turn in scenario.turns:
                    tin, tout = _turn_tokens(len(turn.user), history)
                    est.calls += 1
                    est.llm_input_tokens += tin
                    est.llm_output_tokens += tout
                    history += len(turn.user) + TYPICAL_REPLY_CHARS
        out.append(est)
    return CostPlan(
        stages=out,
        assumptions={
            "spoken_chars_per_second": SPOKEN_CHARS_PER_SECOND,
            "typical_reply_chars": TYPICAL_REPLY_CHARS,
            "chars_per_token": CHARS_PER_TOKEN,
            "system_prompt_tokens": SYSTEM_PROMPT_TOKENS,
        },
        prices=json.loads(pricing_path.read_text(encoding="utf-8")),
    )
