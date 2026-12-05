"""Evaluation framework: dataset, normalization/scoring, cost plan, runner and report.

All offline: fake STT/LLM/TTS, outputs under tmp_path.
"""

from __future__ import annotations

import csv
import json

import pytest

from app.evaluation.cost import estimate
from app.evaluation.dataset import VerificationLog, load_scenarios, load_utterances
from app.evaluation.normalization import normalize
from app.evaluation.report import build_report, code_switch_recall, stats
from app.evaluation.runner import EvaluationRun, evaluate_e2e, evaluate_llm, evaluate_stt, prepare_audio
from app.evaluation.scoring import score_transcript
from app.pipeline.voice_agent import VoiceAgent
from app.services.tts.base import SynthesisResult
from tests.conftest import FakeLLM, FakeSTT, FakeTTS, make_conversations, make_speech, make_wav


class WavTTS(FakeTTS):
    """Returns a real WAV clip so the runner's audio validation accepts it."""

    async def synthesize(self, text, *, voice_id=None, options=None):  # type: ignore[override]
        await super().synthesize(text, voice_id=voice_id, options=options)
        return SynthesisResult(
            audio=make_wav(1.0), content_type="audio/wav", output_format="wav", provider=self.name,
            voice_id=voice_id, latency_ms=100.0, total_latency_ms=105.0, chars_billed=len(text), duration_seconds=1.0,
        )


class ReferenceSTT(FakeSTT):
    """Transcribes every clip as a fixed text (set per test)."""


# --- Dataset ------------------------------------------------------------------------------
def test_dataset_has_20_utterances_per_language_with_unique_ids() -> None:
    data = load_utterances()
    counts = {lang: sum(u.language == lang for u in data.utterances) for lang in ("en", "hi", "hinglish")}
    assert all(n >= 20 for n in counts.values()), counts
    assert len({u.sample_id for u in data.utterances}) == len(data.utterances)
    assert all(u.reference_native for u in data.utterances if u.language == "hinglish")
    assert len(load_scenarios().scenarios) >= 10


def test_select_limits_per_language() -> None:
    chosen = load_utterances().select(languages=["hi", "en"], limit_per_language=2)
    assert [u.language for u in chosen].count("hi") == 2 and len(chosen) == 4


# --- Normalization / scoring --------------------------------------------------------------
def test_standard_normalization_ignores_case_and_punctuation_only() -> None:
    assert normalize("Hello, World!", "standard") == normalize("hello world", "standard")
    assert normalize("आप कैसे हैं?", "standard") == "आप कैसे हैं"


def test_hindi_and_romanized_hinglish_are_not_equated() -> None:
    score = score_transcript("hi", "आप कैसे हैं", "aap kaise hain")
    assert not score.script_match and score.wer["standard"] == 1.0
    assert any(t.startswith("script_mismatch") for t in score.error_tags)


def test_hinglish_devanagari_transcript_uses_native_reference() -> None:
    score = score_transcript("hinglish", "mera meeting kal hai", "मेरा meeting कल है", reference_native="मेरा meeting कल है")
    assert score.reference_field == "reference_native" and score.wer["standard"] == 0


def test_code_switch_recall_counts_english_and_hindi_words() -> None:
    sample = next(u for u in load_utterances().utterances if u.language == "hinglish")
    recall = code_switch_recall(sample, sample.reference_native or "")
    assert recall["english_word_recall"] in (None, 1.0) and recall["hindi_word_recall"] in (None, 1.0)


def test_stats_handles_empty_and_values() -> None:
    assert stats([])["n"] == 0
    s = stats([1, 2, 3, 4, 10])
    assert s["median"] == 3 and s["p90"] == 10 and s["max"] == 10


# --- Cost plan ----------------------------------------------------------------------------
def test_plan_estimates_without_calling_anything(tmp_path) -> None:
    samples = load_utterances().select(limit_per_language=2)
    plan = estimate(["prepare-audio", "stt", "llm"], samples, load_scenarios().select(limit=2), synthetic_dir=tmp_path)
    by_stage = {s.stage: s for s in plan.stages}
    assert by_stage["prepare-audio"].tts_chars == sum(len(s.reference) for s in samples)
    assert by_stage["stt"].stt_seconds > 0 and by_stage["stt"].notes  # durations are estimates
    assert by_stage["llm"].calls >= 2
    cost = plan.cost()
    assert cost["tts"] is not None and cost["stt"] is None  # no published STT price: not invented
    assert "ESTIMATED" in plan.render()


# --- Runner + report ----------------------------------------------------------------------
@pytest.fixture
def eval_agent(tmp_path) -> tuple[VoiceAgent, ReferenceSTT]:
    from app.core.jsonl import JsonlLog
    from app.pipeline.metadata import PipelineMetadata

    stt = ReferenceSTT("placeholder")
    agent = VoiceAgent(
        stt=stt,
        conversations=make_conversations(FakeLLM("Sure, here it is.")),
        speech=make_speech(WavTTS(), tmp_path),
        log=JsonlLog(tmp_path / "pipeline.jsonl", PipelineMetadata),
    )
    return agent, stt


async def test_full_offline_run_produces_report(tmp_path, eval_agent) -> None:
    agent, stt = eval_agent
    samples = load_utterances().select(languages=["en", "hi"], limit_per_language=2)
    run = EvaluationRun("test-run", root=tmp_path / "runs")
    dirs = {"human_dir": tmp_path / "none", "synthetic_dir": tmp_path / "audio"}

    tts = await prepare_audio(agent, run, samples, audio_dir=dirs["synthetic_dir"], human_dir=dirs["human_dir"])
    assert [r.status for r in tts] == ["ok"] * 4
    assert all(r.spoken_chars_per_second for r in tts)

    stt.text = samples[0].reference  # first sample exact, others wrong
    stt_records = await evaluate_stt(agent, run, samples, verification=VerificationLog(), **dirs)
    assert stt_records[0].score.wer["standard"] == 0
    assert stt_records[0].audio_kind == "panini_synthetic"
    assert stt_records[0].reference_status == "unverified"

    llm = await evaluate_llm(agent.conversations, run, load_scenarios().select(limit=2))
    assert llm and all(r.status == "ok" for r in llm)
    e2e = await evaluate_e2e(agent, run, samples[:1], **dirs)
    assert e2e[0].pipeline is not None and e2e[0].status == "completed"

    out = await build_report(run)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mock_providers"]  # fake providers are flagged
    assert set(summary["stt"]["by_language"]) == {"en", "hi"}
    assert summary["usage_and_cost"]["usage"]["tts_characters_billed"] > 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "NOT A BENCHMARK" in report and "Human assessments" in report
    with (out / "stt_results.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and rows[0]["wer_standard"] == "0.0"
    for name in ("llm_results.csv", "tts_results.csv", "e2e_results.csv", "stt_error_rates_by_language.png", "latency_by_language.png"):
        assert (out / name).is_file(), name
    assert (run.dir / "human_ratings.csv").is_file()


async def test_human_ratings_are_reported_separately(tmp_path, eval_agent) -> None:
    agent, _ = eval_agent
    run = EvaluationRun("ratings", root=tmp_path / "runs")
    await evaluate_llm(agent.conversations, run, load_scenarios().select(limit=1))
    await build_report(run)
    path = run.dir / "human_ratings.csv"
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(rater="tester", relevance_1to5="4")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = await build_report(run)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["human_ratings"]["raters"] == ["tester"]
    assert "Raters: tester" in (out / "report.md").read_text(encoding="utf-8")


async def test_missing_audio_is_recorded_as_error_not_skipped(tmp_path, eval_agent) -> None:
    agent, stt = eval_agent
    run = EvaluationRun("missing", root=tmp_path / "runs")
    samples = load_utterances().select(limit_per_language=1)
    records = await evaluate_stt(agent, run, samples, verification=VerificationLog(), human_dir=tmp_path / "a", synthetic_dir=tmp_path / "b")
    assert all(r.status == "error" and r.error.code == "missing_audio" for r in records)
    assert not stt.calls


def test_cli_plan_and_validate_are_free(capsys) -> None:
    from scripts.evaluate import main

    assert main(["validate"]) == 0
    assert main(["plan", "all", "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "ESTIMATED" in out and "Reference verification" in out


def test_cli_paid_stage_requires_confirmation(capsys, monkeypatch) -> None:
    from scripts import evaluate

    monkeypatch.setattr(evaluate, "build_container", lambda *_: pytest.fail("must not build services"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert evaluate.main(["stt", "--limit", "1"]) == 1
    assert "Not confirmed" in capsys.readouterr().out
