from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.audio import wav_duration
from app.config import Settings
from app.transcriber import LanguageGuess, Segment


def make_audio(path: Path, parts: list[tuple[str, float]]) -> Path:
    """Build a test file from ('tone' | 'silence', seconds) parts with ffmpeg.
    The output format follows the file extension."""
    inputs, labels = [], []
    for i, (kind, seconds) in enumerate(parts):
        src = f"sine=frequency=440:sample_rate=44100:duration={seconds}" if kind == "tone" \
            else f"anullsrc=r=44100:cl=mono:d={seconds}"
        inputs += ["-f", "lavfi", "-i", src]
        labels.append(f"[{i}:a]")
    graph = f"{''.join(labels)}concat=n={len(parts)}:v=0:a=1[out]"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
         "-filter_complex", graph, "-map", "[out]", str(path)],
        check=True,
    )
    return path


class FakeTranscriber:
    """Stands in for Whisper. Emits one segment per 5 s of chunk audio and can
    be told to fail a given chunk a number of times."""

    def __init__(self, language: str = "en", probability: float = 0.98):
        self.guess = LanguageGuess(language, probability)
        self.failures: dict[int, int] = {}
        self.calls: list[tuple[int, str, str | None]] = []

    def detect_language(self, wav_path):
        return self.guess

    def transcribe(self, wav_path, model, language):
        idx = int(Path(wav_path).stem)  # chunk keys look like chunks/<job>/0003.wav
        self.calls.append((idx, model, language))
        if self.failures.get(idx, 0) > 0:
            self.failures[idx] -= 1
            raise RuntimeError(f"simulated failure on chunk {idx}")
        duration = wav_duration(Path(wav_path))
        segments, t = [], 0.0
        while t < duration:
            segments.append(Segment(t, min(t + 5, duration), f"chunk {idx} at {t:g}"))
            t += 5
        return segments


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        chunk_seconds=10,
        silence_search_seconds=3,
        max_duration_seconds=60,
        run_workers=False,  # tests drive the worker by hand unless they say otherwise
        worker_count=1,
        max_attempts=3,
        retry_base_delay=0,
        poll_interval=0.05,
    )


@pytest.fixture
def fake() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def client(settings, fake):
    app = create_app(settings, transcriber=fake)
    with TestClient(app) as c:
        yield c


def upload(client, path: Path, **form):
    with path.open("rb") as fh:
        return client.post("/transcriptions", files={"file": (path.name, fh)}, data=form)


def wait_for(client, job_id: str, statuses=("completed", "failed"), timeout: float = 30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/transcriptions/{job_id}").json()
        if body["status"] in statuses:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish, last status {body['status']}")
