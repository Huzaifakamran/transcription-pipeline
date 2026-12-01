from __future__ import annotations

from pydantic import BaseModel


class ChunkProgress(BaseModel):
    total: int = 0
    done: int = 0
    pending: int = 0
    processing: int = 0
    failed: int = 0


class FailedChunk(BaseModel):
    index: int
    start: float
    end: float
    attempts: int
    error: str | None


class JobStatus(BaseModel):
    id: str
    filename: str
    status: str
    duration_seconds: float | None
    language: str | None
    language_probability: float | None
    model: str | None
    chunks: ChunkProgress
    progress: float
    error: str | None
    failed_chunks: list[FailedChunk] = []
    created_at: str
    updated_at: str
    completed_at: str | None
    links: dict[str, str]


class Segment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    id: str
    language: str | None
    duration_seconds: float | None
    text: str
    segments: list[Segment]
