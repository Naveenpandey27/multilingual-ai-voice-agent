"""Word and character error rates.

Both use the ``standard`` normalization of :mod:`app.evaluation.normalization`
(case, punctuation and thousands separators ignored; script and spelling kept). CER is
usually more informative for Hindi and code-mixed speech, where word boundaries and
spellings vary. For per-level scores and script matching see
:func:`app.evaluation.scoring.score_transcript`.
"""

from __future__ import annotations

import jiwer

from app.evaluation.normalization import NormalizationLevel, normalize


def word_error_rate(reference: str, hypothesis: str, level: NormalizationLevel = "standard") -> float:
    """Word error rate of ``hypothesis`` against ``reference`` (0.0 is perfect)."""
    return float(jiwer.wer(normalize(reference, level), normalize(hypothesis, level)))


def character_error_rate(reference: str, hypothesis: str, level: NormalizationLevel = "standard") -> float:
    """Character error rate of ``hypothesis`` against ``reference`` (0.0 is perfect)."""
    return float(jiwer.cer(normalize(reference, level), normalize(hypothesis, level)))
