"""Language detection, language decisions and text normalization."""

from app.language.detector import Language, LanguageDetectionResult, detect_language
from app.language.manager import LanguageDecision, LanguageManager
from app.language.normalizer import clean_for_speech, normalize_text

__all__ = [
    "Language",
    "LanguageDecision",
    "LanguageDetectionResult",
    "LanguageManager",
    "clean_for_speech",
    "detect_language",
    "normalize_text",
]
