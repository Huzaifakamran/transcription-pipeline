import wave

import pytest

from app import audio
from app.audio import AudioError, plan_chunks
from tests.conftest import make_audio


def test_short_audio_is_one_chunk():
    assert plan_chunks(42.0, 600) == [(0.0, 42.0)]


def test_hard_cuts_when_there_are_no_pauses():
    assert plan_chunks(25.0, 10) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]


def test_cut_moves_back_into_a_pause():
    # pause between 8.5 and 9.5s, we may look 3s back from the 10s limit
    chunks = plan_chunks(25.0, 10, silences=[(8.5, 9.5)], search_seconds=3)
    assert chunks[0] == (0.0, 9.0)
    assert chunks[1][0] == 9.0


def test_pause_outside_search_window_is_ignored():
    chunks = plan_chunks(25.0, 10, silences=[(2.0, 4.0)], search_seconds=3)
    assert chunks[0] == (0.0, 10.0)


@pytest.mark.parametrize("duration", [0.5, 10.0, 10.01, 599.9, 600, 3601.7, 4 * 3600])
def test_chunks_cover_everything_and_respect_limit(duration):
    silences = [(t, t + 0.8) for t in range(7, int(duration), 13)]
    chunks = plan_chunks(duration, 600, silences=silences, search_seconds=30)
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == duration
    for (s1, e1), (s2, _) in zip(chunks, chunks[1:]):
        assert e1 == s2  # contiguous, nothing lost or repeated
    assert all(0 < e - s <= 600 for s, e in chunks)


@pytest.mark.parametrize("ext", ["wav", "mp3", "flac", "m4a", "ogg"])
def test_probe_and_normalize_every_format(tmp_path, ext):
    src = make_audio(tmp_path / f"in.{ext}", [("tone", 3)])
    info = audio.probe(src)
    assert info.duration == pytest.approx(3, abs=0.1)

    out = tmp_path / "out.wav"
    audio.normalize(src, out)
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
    assert audio.wav_duration(out) == pytest.approx(3, abs=0.1)


def test_probe_rejects_files_that_are_not_audio(tmp_path):
    fake = tmp_path / "notes.mp3"
    fake.write_text("definitely not audio " * 100)
    with pytest.raises(AudioError):
        audio.probe(fake)


def test_detect_silences_finds_the_gap(tmp_path):
    src = make_audio(tmp_path / "gap.wav", [("tone", 4), ("silence", 1.5), ("tone", 4)])
    wav = tmp_path / "gap16k.wav"
    audio.normalize(src, wav)
    silences = audio.detect_silences(wav, audio.wav_duration(wav))
    assert len(silences) == 1
    start, end = silences[0]
    assert start == pytest.approx(4.0, abs=0.1)
    assert end == pytest.approx(5.5, abs=0.1)


def test_split_wav_is_sample_exact(tmp_path):
    src = make_audio(tmp_path / "long.wav", [("tone", 25)])
    wav = tmp_path / "norm.wav"
    audio.normalize(src, wav)
    plan = plan_chunks(audio.wav_duration(wav), 10)
    paths = audio.split_wav(wav, plan, tmp_path / "chunks")

    assert len(paths) == 3
    with wave.open(str(wav), "rb") as w:
        total = w.getnframes()
    frames = 0
    for p in paths:
        with wave.open(str(p), "rb") as w:
            frames += w.getnframes()
            assert w.getframerate() == 16000
    assert frames == total
