"""Language detection, model selection and the Whisper wrapper."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .audio import read_samples, wav_duration
from .config import Settings

log = logging.getLogger(__name__)

DETECTION_CLIP_SECONDS = 45
DETECTION_SAMPLES = 3


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class LanguageGuess:
    language: str
    probability: float


@dataclass(frozen=True)
class ModelChoice:
    model: str
    language: str | None  # None = let Whisper detect it per chunk


class Transcriber(Protocol):
    def detect_language(self, wav_path: Path) -> LanguageGuess: ...

    def transcribe(self, wav_path: Path, model: str, language: str | None) -> list[Segment]: ...


def choose_model(settings: Settings, requested: str | None, guess: LanguageGuess | None) -> ModelChoice:
    """English goes to the English-only Whisper model (more accurate for the
    same size). Everything else goes to the multilingual one. If we're not
    confident about the language - e.g. Urdu/English or Hindi/English mixed
    speech - we don't force one and let Whisper decide for each chunk."""
    if requested:
        if requested == "en":
            return ModelChoice(settings.english_model, "en")
        return ModelChoice(settings.multilingual_model, requested)

    if guess and guess.probability >= settings.language_min_probability:
        if guess.language == "en":
            return ModelChoice(settings.english_model, "en")
        return ModelChoice(settings.multilingual_model, guess.language)

    return ModelChoice(settings.multilingual_model, None)


def sample_offsets(duration: float, clip: float = DETECTION_CLIP_SECONDS, samples: int = DETECTION_SAMPLES) -> list[float]:
    """Where to listen for language detection: start, middle and end, so a
    long intro in one language doesn't decide it for the whole file."""
    if duration <= clip * samples:
        return [0.0]
    step = (duration - clip) / (samples - 1)
    return [round(i * step, 3) for i in range(samples)]


class WhisperTranscriber:
    """OpenAI Whisper models, run through faster-whisper (CTranslate2).
    Same weights and output as openai-whisper, but several times faster on
    CPU and lighter on memory. Models are downloaded on first use."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict = {}
        self._lock = threading.Lock()

    def _load(self, name: str):
        with self._lock:
            model = self._models.get(name)
            if model is None:
                from faster_whisper import WhisperModel

                log.info("loading whisper model '%s'", name)
                model = WhisperModel(
                    name,
                    device=self.settings.whisper_device,
                    compute_type=self.settings.whisper_compute_type,
                    num_workers=max(1, self.settings.worker_count),
                )
                self._models[name] = model
            return model

    def detect_language(self, wav_path: Path) -> LanguageGuess:
        from faster_whisper.vad import get_speech_timestamps

        model = self._load(self.settings.detection_model)
        totals: dict[str, float] = defaultdict(float)
        used = 0
        for offset in sample_offsets(wav_duration(wav_path)):
            clip = read_samples(wav_path, offset, DETECTION_CLIP_SECONDS)
            # Whisper still "detects" a language on silence (usually nonsense),
            # so only score clips that actually contain speech.
            if not get_speech_timestamps(clip):
                continue
            _, _, probs = model.detect_language(audio=clip, vad_filter=True)
            for lang, p in probs:
                totals[lang] += p
            used += 1

        if not used:
            return LanguageGuess("unknown", 0.0)
        language = max(totals, key=totals.get)
        return LanguageGuess(language, totals[language] / used)

    def transcribe(self, wav_path: Path, model: str, language: str | None) -> list[Segment]:
        whisper = self._load(model)
        segments, _ = whisper.transcribe(
            read_samples(wav_path),
            language=language,
            beam_size=5,
            vad_filter=True,  # skip silence/music, a common cause of made-up text
            condition_on_previous_text=False,  # one bad segment can't snowball into repeats
        )
        result = []
        for s in segments:
            text = s.text.strip()
            # Whisper sometimes emits "." or "..." segments on near-silence at
            # the end of a clip. They carry no words, so drop them.
            if any(ch.isalnum() for ch in text):
                result.append(Segment(round(s.start, 3), round(s.end, 3), text))
        return result
