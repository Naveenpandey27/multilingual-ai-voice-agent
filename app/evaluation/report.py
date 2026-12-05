"""Turn a run directory of measured records into CSVs, a JSON summary, charts and a
Markdown report.

Only recorded measurements are used. Subjective quality (LLM relevance, TTS
pronunciation and naturalness) comes exclusively from ``human_ratings.csv`` filled in
by a person; until then the report says so instead of guessing.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from app.evaluation.dataset import Utterance, load_utterances
from app.evaluation.normalization import normalize
from app.evaluation.runner import E2ERecord, EvaluationRun, LlmRecord, SttRecord, TtsRecord

LANGUAGES = ("en", "hi", "hinglish")
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish", "mixed": "Mixed"}
# Validated categorical palette (dataviz reference palette, slots 1-3; stage colors slots 7, 5, 6).
LANGUAGE_COLORS = {"en": "#257de0", "hi": "#f47230", "hinglish": "#00b894"}
STAGE_COLORS = {"transcription": "#6a4ce2", "llm": "#ee7fac", "tts": "#008a17"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PLAUSIBLE_CHARS_PER_SECOND = (5.0, 30.0)
RATING_FIELDS = ["kind", "item_id", "language", "text", "rater", "relevance_1to5", "helpfulness_1to5", "pronunciation_1to5", "naturalness_1to5", "notes"]


# --- Statistics helpers -------------------------------------------------------------------
def _clean(values: Iterable[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None]


def stats(values: Iterable[float | None]) -> dict[str, float | int | None]:
    data = sorted(_clean(values))
    if not data:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    p90 = data[min(len(data) - 1, max(0, round(0.9 * len(data) + 0.5) - 1))]
    return {
        "n": len(data),
        "mean": round(statistics.fmean(data), 4),
        "median": round(statistics.median(data), 4),
        "p90": round(p90, 4),
        "min": round(data[0], 4),
        "max": round(data[-1], 4),
    }


def rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _group(records: Iterable[Any], key: Callable[[Any], str]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    return dict(groups)


# --- STT ----------------------------------------------------------------------------------
def code_switch_recall(sample: Utterance, prediction: str) -> dict[str, float | None]:
    """For Hinglish: share of the reference's English (Latin) words and Hindi (Devanagari)
    words that appear in the transcript, using the native-script reference."""
    if sample.language != "hinglish" or not sample.reference_native:
        return {"english_word_recall": None, "hindi_word_recall": None}
    ref = normalize(sample.reference_native, "standard").split()
    hyp = Counter(normalize(prediction, "lenient").split())
    english = [w for w in ref if w.isascii() and not w.isdigit()]
    hindi = [normalize(w, "lenient") for w in ref if not w.isascii()]

    def recall(words: list[str]) -> float | None:
        if not words:
            return None
        found = Counter(words)
        return round(sum(min(n, hyp[w]) for w, n in found.items()) / len(words), 4)

    return {"english_word_recall": recall(english), "hindi_word_recall": recall(hindi)}


def summarize_stt(records: list[SttRecord], samples: dict[str, Utterance]) -> dict[str, Any]:
    def block(group: list[SttRecord]) -> dict[str, Any]:
        ok = [r for r in group if r.status == "ok" and r.score]
        matched = [r for r in ok if r.score.script_match]  # type: ignore[union-attr]
        out: dict[str, Any] = {
            "samples": len(group),
            "transcribed": len(ok),
            "failed": len(group) - len(ok),
            "script_mismatches": len(ok) - len(matched),
            "human_verified_references": sum(r.reference_status == "verified" for r in group),
            "audio_kinds": dict(Counter(r.audio_kind or "missing" for r in group)),
        }
        for level in ("raw", "standard", "lenient"):
            out[f"wer_{level}"] = stats(r.score.wer[level] for r in ok)  # type: ignore[union-attr]
            out[f"cer_{level}"] = stats(r.score.cer[level] for r in ok)  # type: ignore[union-attr]
        out["wer_standard_script_matched"] = stats(r.score.wer["standard"] for r in matched)  # type: ignore[union-attr]
        out["cer_standard_script_matched"] = stats(r.score.cer["standard"] for r in matched)  # type: ignore[union-attr]
        out["latency_ms"] = stats(r.latency_ms for r in ok)
        out["real_time_factor"] = stats(
            r.latency_ms / 1000 / r.audio_seconds for r in ok if r.latency_ms and r.audio_seconds
        )
        out["error_tags"] = dict(Counter(t for r in ok for t in r.score.error_tags))  # type: ignore[union-attr]
        return out

    by_language = {lang: block(group) for lang, group in sorted(_group(records, lambda r: r.language).items())}
    hinglish = [r for r in records if r.language == "hinglish" and r.status == "ok" and r.prediction is not None]
    recalls = [code_switch_recall(samples[r.sample_id], r.prediction or "") for r in hinglish if r.sample_id in samples]
    return {
        "overall": block(records),
        "by_language": by_language,
        "by_language_and_audio": {
            f"{lang}/{kind}": block(group)
            for (lang, kind), group in sorted(_group(records, lambda r: (r.language, r.audio_kind or "missing")).items())
        },
        "by_length": {k: block(g) for k, g in sorted(_group(records, lambda r: r.length_bucket).items())},
        "by_feature": {
            feature: block([r for r in records if feature in r.features])
            for feature in ("numbers", "technical", "code_switch", "names")
            if any(feature in r.features for r in records)
        },
        "hinglish_code_switching": {
            "english_word_recall": stats(x["english_word_recall"] for x in recalls),
            "hindi_word_recall": stats(x["hindi_word_recall"] for x in recalls),
            "transcript_scripts": dict(Counter(r.score.hypothesis_script for r in hinglish if r.score)),
        },
    }


def stt_error_analysis(records: list[SttRecord], samples: dict[str, Utterance], worst: int = 5) -> dict[str, Any]:
    analysis: dict[str, Any] = {}
    for lang, group in sorted(_group([r for r in records if r.score], lambda r: r.language).items()):
        pairs = Counter(tuple(p) for r in group if r.score.alignment for p in r.score.alignment.substituted_pairs)  # type: ignore[union-attr]
        deletions = sum(r.score.alignment.deletions for r in group if r.score.alignment)  # type: ignore[union-attr]
        insertions = sum(r.score.alignment.insertions for r in group if r.score.alignment)  # type: ignore[union-attr]
        substitutions = sum(r.score.alignment.substitutions for r in group if r.score.alignment)  # type: ignore[union-attr]
        ranked = sorted(group, key=lambda r: r.score.wer["standard"], reverse=True)[:worst]  # type: ignore[union-attr]
        analysis[lang] = {
            "operations": {"substitutions": substitutions, "deletions": deletions, "insertions": insertions},
            "top_substitutions": [{"reference": a, "transcript": b, "count": n} for (a, b), n in pairs.most_common(10)],
            "error_tags": dict(Counter(t for r in group for t in r.score.error_tags)),  # type: ignore[union-attr]
            "worst_samples": [
                {
                    "sample_id": r.sample_id,
                    "wer_standard": r.score.wer["standard"],  # type: ignore[union-attr]
                    "cer_standard": r.score.cer["standard"],  # type: ignore[union-attr]
                    "reference": samples[r.sample_id].reference_native
                    if r.score.reference_field == "reference_native"  # type: ignore[union-attr]
                    else samples[r.sample_id].reference,
                    "transcript": r.prediction,
                    "tags": r.score.error_tags,  # type: ignore[union-attr]
                }
                for r in ranked
                if r.sample_id in samples
            ],
        }
    return analysis


# --- LLM / TTS / E2E ----------------------------------------------------------------------
def summarize_llm(records: list[LlmRecord]) -> dict[str, Any]:
    def block(group: list[LlmRecord]) -> dict[str, Any]:
        ok = [r for r in group if r.status == "ok"]
        names = sorted({name for r in ok for name in r.checks})
        return {
            "turns": len(group),
            "errors": len(group) - len(ok),
            "latency_ms": stats(r.latency_ms for r in ok),
            "completion_tokens": stats(r.completion_tokens for r in ok),
            "total_tokens": stats(r.total_tokens for r in ok),
            "check_pass_rates": {
                name: {
                    "passed": sum(r.checks[name] for r in ok if name in r.checks),
                    "of": sum(name in r.checks for r in ok),
                    "rate": rate(sum(r.checks[name] for r in ok if name in r.checks), sum(name in r.checks for r in ok)),
                }
                for name in names
            },
        }

    scenarios = _group(records, lambda r: r.scenario_id)
    successful = sum(all(r.status == "ok" and all(r.checks.values()) for r in turns) for turns in scenarios.values())
    return {
        "overall": block(records),
        "by_expected_language": {k: block(g) for k, g in sorted(_group(records, lambda r: r.expected_language or "any").items())},
        "scenarios": len(scenarios),
        "scenarios_all_checks_passed": successful,
        "scenario_success_rate": rate(successful, len(scenarios)),
    }


def summarize_tts(records: list[TtsRecord], stt: list[SttRecord]) -> dict[str, Any]:
    round_trip = {r.sample_id: r.score.cer["standard"] for r in stt if r.score and r.audio_kind == "panini_synthetic"}
    lo, hi = PLAUSIBLE_CHARS_PER_SECOND

    def block(group: list[TtsRecord]) -> dict[str, Any]:
        ok = [r for r in group if r.status == "ok"]
        implausible = [r.sample_id for r in ok if r.spoken_chars_per_second is not None and not lo <= r.spoken_chars_per_second <= hi]
        return {
            "samples": len(group),
            "errors": len(group) - len(ok),
            "latency_ms": stats(r.latency_ms for r in ok),
            "chars": stats(r.chars for r in ok),
            "audio_seconds": stats(r.duration_seconds for r in ok),
            "spoken_chars_per_second": stats(r.spoken_chars_per_second for r in ok),
            "duration_outliers": implausible,
            "voices": dict(Counter(f"{r.voice_name} ({r.voice_native_language})" for r in ok)),
            "native_voice_rate": rate(
                sum(
                    bool(r.voice_native_language)
                    and r.voice_native_language.lower() in {"en": ("english",), "hi": ("hindi", "hinglish"), "hinglish": ("hinglish", "hindi")}[r.language]
                    for r in ok
                ),
                len(ok),
            ),
            "round_trip_cer": stats(round_trip.get(r.sample_id) for r in ok),
        }

    return {"overall": block(records), "by_language": {k: block(g) for k, g in sorted(_group(records, lambda r: r.language).items())}}


def summarize_e2e(records: list[E2ERecord]) -> dict[str, Any]:
    def block(group: list[E2ERecord]) -> dict[str, Any]:
        statuses = Counter(r.status for r in group)
        done = [r.pipeline for r in group if r.pipeline]
        stage = lambda name: stats(p.stages[name].latency_ms for p in done if name in p.stages and p.stages[name].status == "ok")  # noqa: E731
        return {
            "turns": len(group),
            "completed": statuses["completed"],
            "partial": statuses["partial"],
            "failed": statuses["failed"],
            "successful_turn_rate": rate(statuses["completed"], len(group)),
            "pipeline_failure_rate": rate(len(group) - statuses["completed"], len(group)),
            "total_ms": stats(p.total_ms for p in done if p.status == "completed"),
            "stage_ms": {name: stage(name) for name in ("transcription", "llm", "tts")},
            "errors": dict(Counter(f"{e.stage}:{e.code}" for p in done for e in p.errors) + Counter(r.error.code for r in group if r.error)),
        }

    return {"overall": block(records), "by_language": {k: block(g) for k, g in sorted(_group(records, lambda r: r.language).items())}}


def usage_and_cost(run: dict[str, list[Any]], pricing: dict[str, Any]) -> dict[str, Any]:
    e2e = [r.pipeline for r in run["e2e"] if r.pipeline]
    stt_seconds = sum(_clean(r.seconds_billed for r in run["stt"])) + sum(_clean(p.usage.stt_seconds_billed for p in e2e))
    tts_chars = sum(_clean(r.chars_billed for r in run["tts"])) + sum(_clean(p.usage.tts_chars_billed for p in e2e))
    tokens_in = sum(_clean(r.prompt_tokens for r in run["llm"])) + sum(_clean(p.usage.llm_prompt_tokens for p in e2e))
    tokens_out = sum(_clean(r.completion_tokens for r in run["llm"])) + sum(_clean(p.usage.llm_completion_tokens for p in e2e))

    def cost(amount: float, price: float | None) -> float | None:
        return round(amount * price, 6) if price is not None else None

    llm = pricing.get("llm", {})
    costs = {
        "stt": cost(stt_seconds, pricing.get("stt", {}).get("price_per_unit")),
        "tts": cost(tts_chars, pricing.get("tts", {}).get("price_per_unit")),
        "llm": (
            round(tokens_in * llm["price_per_input_token"] + tokens_out * llm["price_per_output_token"], 6)
            if llm.get("price_per_input_token") is not None and llm.get("price_per_output_token") is not None
            else None
        ),
    }
    known = [c for c in costs.values() if c is not None]
    return {
        "usage": {
            "stt_seconds_billed": round(stt_seconds, 2),
            "tts_characters_billed": int(tts_chars),
            "llm_input_tokens": int(tokens_in),
            "llm_output_tokens": int(tokens_out),
        },
        "estimated_cost": {**costs, "currency": pricing.get("currency", "USD"), "known_total": round(sum(known), 6) if known else None},
        "pricing_sources": {k: v.get("source") for k, v in pricing.items() if isinstance(v, dict)},
        "note": "Usage is what the providers reported for this run. A null cost means no published price; nothing is assumed.",
    }


# --- CSV ----------------------------------------------------------------------------------
def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:  # BOM: Excel shows Devanagari correctly
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stt_rows(records: list[SttRecord], samples: dict[str, Utterance]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        s = r.score
        sample = samples.get(r.sample_id)
        rows.append(
            {
                "sample_id": r.sample_id, "language": r.language, "category": r.category, "length": r.length_bucket,
                "features": ";".join(r.features), "audio_kind": r.audio_kind, "audio_voice": r.audio_voice,
                "reference_status": r.reference_status, "status": r.status,
                "reference_used": s.reference_field if s else None,
                "reference": (sample.reference_native if s and s.reference_field == "reference_native" else sample.reference) if sample else None,
                "prediction": r.prediction, "detected_language": r.detected_language,
                "transcript_script": s.hypothesis_script if s else None, "script_match": s.script_match if s else None,
                **{f"wer_{k}": v for k, v in (s.wer if s else {}).items()},
                **{f"cer_{k}": v for k, v in (s.cer if s else {}).items()},
                "substitutions": s.alignment.substitutions if s and s.alignment else None,
                "deletions": s.alignment.deletions if s and s.alignment else None,
                "insertions": s.alignment.insertions if s and s.alignment else None,
                "error_tags": ";".join(s.error_tags) if s else None,
                "latency_ms": r.latency_ms, "total_latency_ms": r.total_latency_ms, "attempts": r.attempts,
                "audio_seconds": r.audio_seconds, "seconds_billed": r.seconds_billed,
                "provider": r.provider, "model": r.model, "provider_request_id": r.request_id,
                "error": r.error.code if r.error else None,
            }
        )
    return rows


def e2e_rows(records: list[E2ERecord]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        p = r.pipeline
        rows.append(
            {
                "sample_id": r.sample_id, "language": r.language, "audio_kind": r.audio_kind, "status": r.status,
                "request_id": p.request_id if p else None, "transcript": r.transcript, "reply": r.reply,
                "detected_language": p.language.utterance if p else None, "reply_language": p.language.reply if p else None,
                **{f"{k}_ms": (p.stages[k].latency_ms if p and k in p.stages else None) for k in ("validation", "transcription", "llm", "tts")},
                "total_ms": p.total_ms if p else None,
                "input_audio_seconds": p.input_audio_seconds if p else None,
                "output_audio_seconds": p.output_audio_seconds if p else None,
                "llm_total_tokens": p.usage.llm_total_tokens if p else None,
                "tts_chars_billed": p.usage.tts_chars_billed if p else None,
                "errors": ";".join(f"{e.stage}:{e.code}" for e in p.errors) if p else (r.error.code if r.error else None),
            }
        )
    return rows


# --- Charts -------------------------------------------------------------------------------
def _style(ax: Any, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(ax: Any, labels: list[str], values: list[float | None], colors: list[str], fmt: str) -> None:
    xs = range(len(labels))
    heights = [v or 0 for v in values]
    ax.bar(xs, heights, color=colors, width=0.55, edgecolor="white", linewidth=2)
    ax.set_xticks(list(xs), labels)
    top = max(heights or [0]) or 1
    for x, v in zip(xs, values, strict=False):
        ax.text(x, (v or 0) + top * 0.02, "n/a" if v is None else fmt.format(v), ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, top * 1.18)


def render_charts(summary: dict[str, Any], out: Path) -> list[str]:
    """PNG charts; each has a table equivalent in report.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": "white", "axes.facecolor": "white"})
    charts: list[str] = []

    stt = summary.get("stt", {}).get("by_language", {})
    langs = [lang for lang in LANGUAGES if lang in stt]
    if langs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, metric, title in ((axes[0], "wer", "Word error rate (standard normalization)"), (axes[1], "cer", "Character error rate (standard normalization)")):
            _bars(ax, [LANGUAGE_NAMES[lang] for lang in langs], [stt[lang][f"{metric}_standard"]["mean"] for lang in langs], [LANGUAGE_COLORS[lang] for lang in langs], "{:.2f}")
            _style(ax, title, "mean (lower is better)")
        fig.tight_layout()
        fig.savefig(out / "stt_error_rates_by_language.png", dpi=150)
        plt.close(fig)
        charts.append("stt_error_rates_by_language.png")

    panels = []
    for key, title in (("stt", "Speech recognition"), ("tts", "Speech synthesis"), ("e2e", "End-to-end total")):
        block = summary.get(key, {}).get("by_language", {})
        values = {lang: (block[lang]["latency_ms"] if key != "e2e" else block[lang]["total_ms"]) for lang in LANGUAGES if lang in block}
        if any(v["median"] is not None for v in values.values()):
            panels.append((title, values))
    llm = summary.get("llm", {}).get("by_expected_language", {})
    llm_values = {lang: llm[lang]["latency_ms"] for lang in LANGUAGES if lang in llm}
    if any(v["median"] is not None for v in llm_values.values()):
        panels.insert(1, ("LLM reply", llm_values))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), squeeze=False)
        for ax, (title, values) in zip(axes[0], panels, strict=False):
            langs = list(values)
            _bars(ax, [LANGUAGE_NAMES[lang] for lang in langs], [values[lang]["median"] for lang in langs], [LANGUAGE_COLORS[lang] for lang in langs], "{:,.0f}")
            for x, lang in enumerate(langs):
                if values[lang]["p90"] is not None:
                    ax.plot([x - 0.18, x + 0.18], [values[lang]["p90"]] * 2, color=TEXT, linewidth=2)
            top = max([v["p90"] or v["median"] or 0 for v in values.values()] + [1])
            ax.set_ylim(0, top * 1.2)
            _style(ax, title, "ms (bar: median, line: p90)")
        fig.tight_layout()
        fig.savefig(out / "latency_by_language.png", dpi=150)
        plt.close(fig)
        charts.append("latency_by_language.png")

    e2e = summary.get("e2e", {}).get("by_language", {})
    langs = [lang for lang in LANGUAGES if lang in e2e and any(e2e[lang]["stage_ms"][s]["median"] for s in STAGE_COLORS)]
    if langs:
        fig, ax = plt.subplots(figsize=(8, 0.6 + 0.7 * len(langs)))
        lefts = [0.0] * len(langs)
        for stage, color in STAGE_COLORS.items():
            widths = [e2e[lang]["stage_ms"][stage]["median"] or 0 for lang in langs]
            ax.barh(range(len(langs)), widths, left=lefts, color=color, height=0.5, edgecolor="white", linewidth=2, label={"transcription": "Valmiki STT", "llm": "LLM", "tts": "Pāṇini TTS"}[stage])
            lefts = [a + b for a, b in zip(lefts, widths, strict=False)]
        ax.set_yticks(range(len(langs)), [LANGUAGE_NAMES[lang] for lang in langs])
        ax.invert_yaxis()
        ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=3, bbox_to_anchor=(1, 1))
        _style(ax, "Median time per pipeline stage", "")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.yaxis.grid(False)
        ax.set_xlabel("ms", color=TEXT_2, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "e2e_stage_breakdown.png", dpi=150)
        plt.close(fig)
        charts.append("e2e_stage_breakdown.png")
    return charts


# --- Human ratings ------------------------------------------------------------------------
def write_ratings_template(path: Path, run: dict[str, list[Any]], samples: dict[str, Utterance]) -> None:
    rows = []
    for r in run["llm"]:
        if r.status == "ok":
            rows.append({"kind": "llm_reply", "item_id": f"{r.scenario_id}#{r.turn_index}", "language": r.expected_language, "text": f"USER: {r.user} | ASSISTANT: {r.reply}"})
    for r in run["tts"]:
        if r.status == "ok" and r.sample_id in samples:
            rows.append({"kind": "tts_audio", "item_id": r.sample_id, "language": r.language, "text": samples[r.sample_id].reference})
    for r in run["e2e"]:
        if r.pipeline and r.reply:
            rows.append({"kind": "e2e_reply", "item_id": r.sample_id, "language": r.language, "text": f"HEARD: {r.transcript} | REPLY: {r.reply}"})
    if rows:
        _write_csv(path, [{field: row.get(field, "") for field in RATING_FIELDS} for row in rows])


def summarize_ratings(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    scored = defaultdict(lambda: defaultdict(list))
    raters = set()
    for row in rows:
        for field in ("relevance_1to5", "helpfulness_1to5", "pronunciation_1to5", "naturalness_1to5"):
            value = (row.get(field) or "").strip()
            if value:
                try:
                    score = float(value)
                except ValueError:
                    continue
                if 1 <= score <= 5:
                    scored[(row["kind"], row.get("language") or "any")][field].append(score)
                    raters.add(row.get("rater") or "anonymous")
    if not scored:
        return None
    return {
        "raters": sorted(raters),
        "scores": {f"{kind}/{lang}": {field: stats(values) for field, values in fields.items()} for (kind, lang), fields in scored.items()},
    }


# --- Markdown -----------------------------------------------------------------------------
def _fmt(value: Any, spec: str = "{:.3f}") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return spec.format(value)
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_fmt(c) if not isinstance(c, str) else c for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render_markdown(summary: dict[str, Any], charts: list[str], manifest: dict[str, Any]) -> str:
    md: list[str] = [f"# Evaluation report — run `{manifest.get('run_id')}`", ""]
    providers = summary.get("providers", {})
    if summary.get("mock_providers"):
        md += ["> **⚠️ NOT A BENCHMARK.** This run used mock/fake providers "
               f"({', '.join(summary['mock_providers'])}). Its numbers only show that the framework works.", ""]
    md += [
        f"Created: {manifest.get('created_at')} · dataset `{manifest.get('dataset', {}).get('fingerprint')}` · "
        f"providers: {', '.join(f'{k}={v}' for k, v in providers.items() if v) or 'n/a'}",
        "",
        "**How to read this report.** Sections 1–5 are *measured*: every number comes from a recorded "
        "API call in this run (raw records in the `*.jsonl` files and the CSVs). Section 6 is *subjective*: "
        "human ratings, shown only if someone filled in `human_ratings.csv`. Results are compared per language "
        "rather than as one overall average. Normalization levels are explained in `docs/evaluation.md`.",
        "",
    ]

    stt = summary.get("stt")
    if stt and stt["overall"]["samples"]:
        md += ["## 1. Speech-to-text (Valmiki) — measured", ""]
        md.append(_table(
            ["Language", "Samples", "OK", "Failed", "Script mismatch", "Verified refs", "WER raw", "WER standard", "WER lenient", "CER standard", "WER std (script-matched)", "Latency median ms", "Latency p90 ms", "RTF median"],
            [[LANGUAGE_NAMES.get(lang, lang), b["samples"], b["transcribed"], b["failed"], b["script_mismatches"], b["human_verified_references"],
              b["wer_raw"]["mean"], b["wer_standard"]["mean"], b["wer_lenient"]["mean"], b["cer_standard"]["mean"], b["wer_standard_script_matched"]["mean"],
              _fmt(b["latency_ms"]["median"], "{:,.0f}"), _fmt(b["latency_ms"]["p90"], "{:,.0f}"), b["real_time_factor"]["median"]]
             for lang, b in stt["by_language"].items()],
        ))
        md += ["", "WER/CER values are means over transcribed samples. RTF = API latency ÷ audio duration.", ""]
        audio = stt.get("by_language_and_audio", {})
        if audio:
            md += ["**By audio source** (synthetic Pāṇini audio measures Valmiki on synthetic speech, not on human speech):", ""]
            md.append(_table(["Language / audio", "Samples", "WER standard", "CER standard"], [[k, b["samples"], b["wer_standard"]["mean"], b["cer_standard"]["mean"]] for k, b in audio.items()]))
            md.append("")
        cs = stt["hinglish_code_switching"]
        if cs["english_word_recall"]["n"]:
            md += ["**Hinglish code-switching.** Share of the reference's English and Hindi words found in the transcript "
                   f"(native-script reference): English words {_fmt(cs['english_word_recall']['mean'])}, Hindi words "
                   f"{_fmt(cs['hindi_word_recall']['mean'])}. Transcript scripts: {cs['transcript_scripts']}.", ""]
        if stt.get("by_feature"):
            md.append(_table(["Feature", "Samples", "WER standard", "CER standard"], [[k, b["samples"], b["wer_standard"]["mean"], b["cer_standard"]["mean"]] for k, b in stt["by_feature"].items()]))
            md.append("")

    analysis = summary.get("stt_error_analysis")
    if analysis:
        md += ["### Error analysis", ""]
        for lang, a in analysis.items():
            ops = a["operations"]
            md += [f"**{LANGUAGE_NAMES.get(lang, lang)}** — substitutions {ops['substitutions']}, deletions {ops['deletions']}, insertions {ops['insertions']}. Tags: {a['error_tags'] or 'none'}"]
            if a["top_substitutions"]:
                md.append("Top substitutions: " + ", ".join(f"`{s['reference']}` → `{s['transcript']}` ×{s['count']}" for s in a["top_substitutions"][:6]))
            for w in a["worst_samples"][:3]:
                if w["wer_standard"]:
                    md.append(f"- `{w['sample_id']}` WER {w['wer_standard']:.2f}: ref «{w['reference']}» → «{w['transcript']}» ({', '.join(w['tags'])})")
            md.append("")

    llm = summary.get("llm")
    if llm and llm["overall"]["turns"]:
        md += ["## 2. LLM responses — measured (automatic checks)", ""]
        o = llm["overall"]
        md.append(_table(["Check", "Passed", "Of", "Rate"], [[k, v["passed"], v["of"], v["rate"]] for k, v in o["check_pass_rates"].items()]))
        md += ["", _table(
            ["Expected language", "Turns", "Errors", "Latency median ms", "Latency p90 ms", "Output tokens median", "Language check"],
            [[LANGUAGE_NAMES.get(k, k), b["turns"], b["errors"], _fmt(b["latency_ms"]["median"], "{:,.0f}"), _fmt(b["latency_ms"]["p90"], "{:,.0f}"),
              _fmt(b["completion_tokens"]["median"], "{:,.0f}"), (b["check_pass_rates"].get("language") or {}).get("rate")]
             for k, b in llm["by_expected_language"].items()],
        ), "", f"Scenarios with every turn passing every check: {llm['scenarios_all_checks_passed']} of {llm['scenarios']} "
           f"(rate {_fmt(llm['scenario_success_rate'])}). Relevance and helpfulness are not auto-scored; see section 6.", ""]

    tts = summary.get("tts")
    if tts and tts["overall"]["samples"]:
        md += ["## 3. Text-to-speech (Pāṇini) — measured", ""]
        md.append(_table(
            ["Language", "Samples", "Errors", "Latency median ms", "Latency p90 ms", "Audio s median", "Spoken chars/s median", "Native voice", "Round-trip CER", "Duration outliers"],
            [[LANGUAGE_NAMES.get(k, k), b["samples"], b["errors"], _fmt(b["latency_ms"]["median"], "{:,.0f}"), _fmt(b["latency_ms"]["p90"], "{:,.0f}"),
              b["audio_seconds"]["median"], b["spoken_chars_per_second"]["median"], b["native_voice_rate"], b["round_trip_cer"]["mean"], ", ".join(b["duration_outliers"]) or "none"]
             for k, b in tts["by_language"].items()],
        ))
        md += ["", "Round-trip CER: Valmiki's transcript of the Pāṇini audio vs the input text — a proxy for intelligibility and "
               f"output completeness, not a pronunciation score. Duration outliers: spoken rate outside {PLAUSIBLE_CHARS_PER_SECOND} chars/s, "
               "a sign of truncated or padded audio. Pronunciation and naturalness need human ratings (section 6).", ""]

    e2e = summary.get("e2e")
    if e2e and e2e["overall"]["turns"]:
        md += ["## 4. End-to-end voice turns — measured", ""]
        md.append(_table(
            ["Language", "Turns", "Completed", "Partial", "Failed", "Success rate", "Failure rate", "Total median ms", "Total p90 ms", "STT median", "LLM median", "TTS median"],
            [[LANGUAGE_NAMES.get(k, k), b["turns"], b["completed"], b["partial"], b["failed"], b["successful_turn_rate"], b["pipeline_failure_rate"],
              _fmt(b["total_ms"]["median"], "{:,.0f}"), _fmt(b["total_ms"]["p90"], "{:,.0f}"),
              *[_fmt(b["stage_ms"][s]["median"], "{:,.0f}") for s in ("transcription", "llm", "tts")]]
             for k, b in e2e["by_language"].items()],
        ))
        md += ["", f"Errors: {e2e['overall']['errors'] or 'none'}. Processing is upload-and-wait (no streaming).", ""]

    cost = summary.get("usage_and_cost")
    if cost:
        u, c = cost["usage"], cost["estimated_cost"]
        md += ["## 5. API usage and estimated cost — measured usage", "", _table(
            ["Service", "Usage", "Estimated cost"],
            [["Valmiki STT", f"{u['stt_seconds_billed']} s", _fmt(c["stt"], "${:.4f}") if c["stt"] is not None else "price not published"],
             ["Pāṇini TTS", f"{u['tts_characters_billed']} chars", _fmt(c["tts"], "${:.4f}") if c["tts"] is not None else "price not published"],
             ["LLM", f"{u['llm_input_tokens']} in / {u['llm_output_tokens']} out tokens", _fmt(c["llm"], "${:.4f}") if c["llm"] is not None else "price not published"]],
        ), "", cost["note"], ""]

    if charts:
        md += ["## Charts", "", "Each chart repeats numbers from the tables above.", ""] + [f"![{c}]({c})" for c in charts] + [""]

    md += ["## 6. Human assessments — subjective", ""]
    ratings = summary.get("human_ratings")
    if ratings:
        md += [f"Raters: {', '.join(ratings['raters'])}. Scores are 1-5 means.", ""]
        md.append(_table(["Item", "Measure", "n", "Mean", "Median"], [[item, field.replace("_1to5", ""), s["n"], s["mean"], s["median"]] for item, fields in ratings["scores"].items() for field, s in fields.items()]))
    else:
        md.append("No human ratings yet. Fill in `human_ratings.csv` in this folder (1-5 per column, your name in `rater`) and run `python -m scripts.evaluate report` again.")
    md.append("")
    return "\n".join(md)


# --- Entry point --------------------------------------------------------------------------
async def build_report(run: EvaluationRun, *, pricing_path: Path = Path("config/pricing.json")) -> Path:
    samples = {u.sample_id: u for u in load_utterances().utterances}
    data = {"stt": await run.stt.read(), "llm": await run.llm.read(), "tts": await run.tts.read(), "e2e": await run.e2e.read()}
    manifest = run.manifest().model_dump(mode="json")
    out = run.dir / "report"
    out.mkdir(exist_ok=True)

    providers = manifest.get("providers", {})
    observed = {r.provider for r in data["stt"] + data["tts"] + data["llm"] if getattr(r, "provider", None)}
    mock = sorted(p for p in set(filter(None, providers.values())) | observed if any(w in p.lower() for w in ("mock", "fake", "echo")))
    summary: dict[str, Any] = {"run_id": run.run_id, "providers": providers, "mock_providers": mock}
    if data["stt"]:
        summary["stt"] = summarize_stt(data["stt"], samples)
        summary["stt_error_analysis"] = stt_error_analysis(data["stt"], samples)
    if data["llm"]:
        summary["llm"] = summarize_llm(data["llm"])
    if data["tts"]:
        summary["tts"] = summarize_tts(data["tts"], data["stt"])
    if data["e2e"]:
        summary["e2e"] = summarize_e2e(data["e2e"])
    summary["usage_and_cost"] = usage_and_cost(data, json.loads(pricing_path.read_text(encoding="utf-8")))

    ratings_path = run.dir / "human_ratings.csv"
    if not ratings_path.is_file():
        write_ratings_template(ratings_path, data, samples)
    summary["human_ratings"] = summarize_ratings(ratings_path)

    _write_csv(out / "stt_results.csv", stt_rows(data["stt"], samples))
    _write_csv(out / "llm_results.csv", [r.model_dump(mode="json") | {"checks": json.dumps(r.checks), "error": r.error.code if r.error else None} for r in data["llm"]])
    _write_csv(out / "tts_results.csv", [r.model_dump(mode="json") | {"error": r.error.code if r.error else None} for r in data["tts"]])
    _write_csv(out / "e2e_results.csv", e2e_rows(data["e2e"]))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    charts = render_charts(summary, out)
    (out / "report.md").write_text(render_markdown(summary, charts, manifest), encoding="utf-8")
    return out
