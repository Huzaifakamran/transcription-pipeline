"""Render transcript segments as SRT / WebVTT / plain text."""

from __future__ import annotations


def timestamp(seconds: float, sep: str = ".") -> str:
    ms = int(round(max(seconds, 0) * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def to_srt(segments: list[dict]) -> str:
    blocks = [
        f"{i}\n{timestamp(s['start'], ',')} --> {timestamp(s['end'], ',')}\n{s['text']}\n"
        for i, s in enumerate(segments, start=1)
    ]
    return "\n".join(blocks)


def to_vtt(segments: list[dict]) -> str:
    blocks = [f"{timestamp(s['start'])} --> {timestamp(s['end'])}\n{s['text']}\n" for s in segments]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_text(segments: list[dict]) -> str:
    return "\n".join(f"[{timestamp(s['start'])} - {timestamp(s['end'])}] {s['text']}" for s in segments)
