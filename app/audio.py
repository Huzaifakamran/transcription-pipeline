"""ffmpeg / ffprobe helpers: validation, format normalisation and chunking."""

from __future__ import annotations

import json
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000  # what Whisper expects


class AudioError(Exception):
    """The file can't be used as audio. Retrying won't fix it."""


@dataclass(frozen=True)
class AudioInfo:
    duration: float
    codec: str
    sample_rate: int
    channels: int


def _run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{cmd[0]} not found, is ffmpeg installed and on PATH?") from exc


def _tail(text: str, lines: int = 3) -> str:
    return " | ".join(text.strip().splitlines()[-lines:])


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> AudioInfo:
    """Check the file really is audio (don't trust the extension or MIME type)."""
    result = _run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", "-select_streams", "a",
            str(path),
        ],
        timeout=60,
    )
    if result.returncode != 0:
        raise AudioError("file could not be read as audio")

    data = json.loads(result.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise AudioError("no audio stream found in file")

    stream = streams[0]
    duration = _float(data.get("format", {}).get("duration")) or _float(stream.get("duration"))
    if not duration or duration <= 0:
        raise AudioError("could not determine audio duration")

    return AudioInfo(
        duration=duration,
        codec=stream.get("codec_name", "unknown"),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
    )


def normalize(src: Path, dst: Path) -> None:
    """Convert whatever came in (mp3, m4a, flac, ...) to 16 kHz mono PCM wav."""
    result = _run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src),
            "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le", str(dst),
        ]
    )
    if result.returncode != 0:
        raise AudioError(f"ffmpeg could not convert the file: {_tail(result.stderr)}")


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


_SILENCE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def detect_silences(
    path: Path, duration: float, noise_db: int = -35, min_silence: float = 0.5
) -> list[tuple[float, float]]:
    """Return (start, end) of the pauses in the file. Best effort: on any
    ffmpeg problem we just return nothing and fall back to hard cuts."""
    result = _run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-i", str(path),
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
            "-f", "null", "-",
        ]
    )
    if result.returncode != 0:
        return []

    silences: list[tuple[float, float]] = []
    start = None
    for line in result.stderr.splitlines():
        if m := _SILENCE_START.search(line):
            start = max(0.0, float(m.group(1)))
        elif (m := _SILENCE_END.search(line)) and start is not None:
            silences.append((start, float(m.group(1))))
            start = None
    if start is not None:
        silences.append((start, duration))
    return silences


def plan_chunks(
    duration: float,
    chunk_seconds: float,
    silences: list[tuple[float, float]] = (),
    search_seconds: float = 0,
) -> list[tuple[float, float]]:
    """Split [0, duration] into pieces that are never longer than chunk_seconds.

    A hard cut every N seconds can land in the middle of a word, so each cut is
    pulled back to the middle of the longest pause found in the last
    `search_seconds` before the limit. If there is no pause we cut at the limit.
    """
    if duration <= 0:
        return []

    chunks = []
    start = 0.0
    while duration - start > chunk_seconds:
        limit = start + chunk_seconds
        window_start = min(max(start + 1.0, limit - search_seconds), limit)
        cut = round(_best_cut(limit, window_start, silences), 3)
        chunks.append((start, cut))
        start = cut
    chunks.append((start, duration))
    return chunks


def _best_cut(limit: float, window_start: float, silences) -> float:
    best, best_len = limit, 0.0
    for s, e in silences:
        lo, hi = max(s, window_start), min(e, limit)
        if hi - lo > best_len:
            best, best_len = (lo + hi) / 2, hi - lo
    return best


def split_wav(src: Path, plan: list[tuple[float, float]], out_dir: Path) -> list[Path]:
    """Cut a PCM wav into the planned pieces. Plain sample copying, so the
    chunk boundaries are exact and no re-encoding happens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with wave.open(str(src), "rb") as w:
        rate = w.getframerate()
        total = w.getnframes()
        params = w.getparams()
        for idx, (start, end) in enumerate(plan):
            first = min(round(start * rate), total)
            last = min(round(end * rate), total)
            w.setpos(first)
            frames = w.readframes(last - first)

            path = out_dir / f"chunk_{idx:04d}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams(params)
                out.writeframes(frames)
            paths.append(path)
    return paths


def read_samples(path: Path, start: float = 0.0, seconds: float | None = None):
    """Read a 16-bit wav (or part of it) as float32 samples, the format Whisper
    takes. Our chunks are already 16 kHz mono so no decoder is needed here."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        total = w.getnframes()
        w.setpos(min(int(start * rate), total))
        count = total if seconds is None else int(seconds * rate)
        frames = w.readframes(count)
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
