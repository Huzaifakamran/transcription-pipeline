from app.config import Settings
from app.formats import timestamp, to_srt, to_vtt
from app.transcriber import LanguageGuess, Segment, choose_model, sample_offsets
from app.worker import shift_segments

S = Settings(english_model="small.en", multilingual_model="large-v3", language_min_probability=0.7)


def test_english_goes_to_english_model():
    choice = choose_model(S, None, LanguageGuess("en", 0.95))
    assert (choice.model, choice.language) == ("small.en", "en")


def test_confident_other_language_is_forced():
    choice = choose_model(S, None, LanguageGuess("ur", 0.9))
    assert (choice.model, choice.language) == ("large-v3", "ur")


def test_unsure_or_mixed_language_is_left_to_whisper():
    choice = choose_model(S, None, LanguageGuess("en", 0.5))
    assert (choice.model, choice.language) == ("large-v3", None)


def test_requested_language_skips_detection():
    assert choose_model(S, "en", None).model == "small.en"
    assert choose_model(S, "hi", None).language == "hi"


def test_sample_offsets():
    assert sample_offsets(60) == [0.0]
    offsets = sample_offsets(3600)
    assert offsets[0] == 0 and offsets[-1] == 3600 - 45 and len(offsets) == 3


def test_segments_are_moved_to_original_timeline():
    segs = [Segment(0.0, 4.2, "a"), Segment(595.0, 603.0, "b"), Segment(600.0, 600.5, "ghost")]
    shifted = shift_segments(segs, offset=1200.0, chunk_end=1800.0)
    # whisper sometimes runs past the end of the clip: clamp the end, and drop
    # anything that starts after the audio is over
    assert shifted == [Segment(1200.0, 1204.2, "a"), Segment(1795.0, 1800.0, "b")]


def test_timestamp_formatting():
    assert timestamp(3723.456) == "01:02:03.456"
    assert timestamp(61.0006, ",") == "00:01:01,001"
    assert timestamp(-1) == "00:00:00.000"


def test_srt_and_vtt():
    segs = [{"start": 0, "end": 1.5, "text": "hello"}, {"start": 1.5, "end": 3, "text": "world"}]
    assert to_srt(segs).startswith("1\n00:00:00,000 --> 00:00:01,500\nhello\n")
    assert to_vtt(segs).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello\n")


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("CHUNK_SECONDS", "300")
    monkeypatch.setenv("RUN_WORKERS", "false")
    monkeypatch.setenv("ALLOWED_EXTENSIONS", "wav, MP3")
    s = Settings.from_env()
    assert s.chunk_seconds == 300
    assert s.run_workers is False
    assert s.allowed_extensions == frozenset({".wav", ".mp3"})
