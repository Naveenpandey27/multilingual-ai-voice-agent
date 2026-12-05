"""Score a transcript against a reference: WER/CER at each normalization level,
script matching for Hinglish, alignment details and error categories."""

from __future__ import annotations

import re

import jiwer
from pydantic import BaseModel, Field

from app.evaluation.normalization import LEVELS, Script, dominant_script, normalize

_DIGITS = re.compile(r"\d+")
NUMBER_WORDS = frozenset(
    """
    zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen
    fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy
    eighty ninety hundred thousand lakh crore half
    एक दो तीन चार पांच पाँच छह छः सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह
    अठारह उन्नीस बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ हज़ार हजार लाख करोड़ ढाई डेढ़ साढ़े
    """.split()
)


class Alignment(BaseModel):
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    substituted_pairs: list[tuple[str, str]] = Field(default_factory=list)


class TranscriptScore(BaseModel):
    reference_field: str = Field(description="'reference' or 'reference_native'")
    reference_script: Script
    hypothesis_script: Script
    script_match: bool
    wer: dict[str, float] = Field(description="Word error rate per normalization level")
    cer: dict[str, float] = Field(description="Character error rate per normalization level")
    alignment: Alignment | None = Field(description="Word alignment at the standard level")
    error_tags: list[str] = Field(default_factory=list)


def _scripts_compatible(reference: Script, hypothesis: Script) -> bool:
    if reference == hypothesis:
        return True
    # Devanagari text with a few Latin words (or vice versa) is the same convention.
    return {reference, hypothesis} <= {"devanagari", "mixed"}


def choose_reference(language: str, reference: str, reference_native: str | None, hypothesis: str) -> tuple[str, str]:
    """Pick the reference written in the same script convention as the hypothesis.

    Only Hinglish has two references. Raw Hindi and Hinglish text are never treated as
    interchangeable: a Roman reference is only compared with a Roman transcript.
    """
    if language == "hinglish" and reference_native:
        if dominant_script(hypothesis) in ("devanagari", "mixed", "perso_arabic"):
            return "reference_native", reference_native
    return "reference", reference


def _numbers_in(text: str) -> tuple[set[str], bool]:
    tokens = normalize(text, "standard").split()
    return set(_DIGITS.findall(normalize(text, "lenient"))), any(t in NUMBER_WORDS for t in tokens)


def score_transcript(
    language: str, reference: str, hypothesis: str, reference_native: str | None = None
) -> TranscriptScore:
    """Score ``hypothesis`` against the script-matched reference."""
    field, ref = choose_reference(language, reference, reference_native, hypothesis)
    ref_script, hyp_script = dominant_script(ref), dominant_script(hypothesis)

    wer: dict[str, float] = {}
    cer: dict[str, float] = {}
    for level in LEVELS:
        r, h = normalize(ref, level), normalize(hypothesis, level)
        wer[level] = round(float(jiwer.wer(r, h)), 4) if r else float(bool(h))
        cer[level] = round(float(jiwer.cer(r, h)), 4) if r else float(bool(h))

    alignment = None
    r, h = normalize(ref, "standard"), normalize(hypothesis, "standard")
    if r and h:
        out = jiwer.process_words(r, h)
        pairs = []
        for chunk in out.alignments[0]:
            if chunk.type == "substitute":
                ref_words = out.references[0][chunk.ref_start_idx : chunk.ref_end_idx]
                hyp_words = out.hypotheses[0][chunk.hyp_start_idx : chunk.hyp_end_idx]
                pairs.extend(zip(ref_words, hyp_words, strict=False))
        alignment = Alignment(
            hits=out.hits,
            substitutions=out.substitutions,
            deletions=out.deletions,
            insertions=out.insertions,
            substituted_pairs=pairs,
        )

    tags: list[str] = []
    script_match = _scripts_compatible(ref_script, hyp_script)
    if not hypothesis.strip():
        tags.append("empty_transcript")
    elif not script_match:
        tags.append(f"script_mismatch:{hyp_script}")
    if wer["raw"] > 0 and wer["standard"] == 0:
        tags.append("punctuation_or_case_only")
    if wer["standard"] > wer["lenient"]:
        tags.append("devanagari_spelling_variant")
    ref_digits, ref_words = _numbers_in(ref)
    hyp_digits, hyp_words = _numbers_in(hypothesis)
    if ref_digits != hyp_digits and (ref_words or hyp_words):
        tags.append("number_format")
    if wer["standard"] == 0:
        tags.append("exact")

    return TranscriptScore(
        reference_field=field,
        reference_script=ref_script,
        hypothesis_script=hyp_script,
        script_match=script_match,
        wer=wer,
        cer=cer,
        alignment=alignment,
        error_tags=tags,
    )
