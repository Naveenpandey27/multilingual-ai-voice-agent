"""Speech generation: language-aware voice selection, temp audio storage and metadata.

This is the business layer over the provider-neutral TTS interface: the Pāṇini adapter
knows how to call the API, this package decides *what* to synthesize and *with which
voice*, and records what happened.
"""

from app.speech.generator import GeneratedSpeech, SpeechGenerator
from app.speech.storage import AudioFileStore, StoredAudio
from app.speech.voices import VoiceCatalog, VoiceChoice, VoiceConfig, VoiceSelector

__all__ = [
    "AudioFileStore",
    "GeneratedSpeech",
    "SpeechGenerator",
    "StoredAudio",
    "VoiceCatalog",
    "VoiceChoice",
    "VoiceConfig",
    "VoiceSelector",
]
