from __future__ import annotations

import logging
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

from . import audio, formats
from .audio import AudioError
from .config import Settings
from .db import Database
from .schemas import ChunkProgress, FailedChunk, JobStatus, Transcript
from .storage import Storage, build_storage
from .transcriber import Transcriber, WhisperTranscriber
from .worker import Worker, WorkerPool

log = logging.getLogger(__name__)

LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}$")


def create_app(
    settings: Settings | None = None,
    *,
    transcriber: Transcriber | None = None,
    storage: Storage | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.db_path)
    storage = storage or build_storage(settings)
    worker = Worker(settings, db, storage, transcriber or WhisperTranscriber(settings))
    pool = WorkerPool(worker, settings.worker_count, settings.poll_interval)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.work_dir.mkdir(parents=True, exist_ok=True)
        db.init()
        if settings.run_workers:
            pool.start()
        yield
        if settings.run_workers:
            pool.stop(timeout=5)

    app = FastAPI(
        title="Audio Transcription Pipeline",
        version="1.0.0",
        description="Upload audio, get back a timestamped transcript.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = db
    app.state.storage = storage
    app.state.worker = worker

    @app.middleware("http")
    async def reject_oversized_body(request: Request, call_next):
        # Refuse big uploads from the header, before the body is read.
        # (A reverse proxy limit like nginx client_max_body_size should sit in front too.)
        length = request.headers.get("content-length")
        if request.method == "POST" and length and length.isdigit():
            if int(length) > settings.max_upload_bytes + 1024 * 1024:  # + room for multipart overhead
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"File too large, limit is {settings.max_upload_mb} MB"},
                )
        return await call_next(request)

    register_routes(app)
    return app


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else None


def _save_upload(src: BinaryIO, dst: Path, limit: int) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dst.open("wb") as out:
        while block := src.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise HTTPException(413, f"File too large, limit is {limit // (1024 * 1024)} MB")
            out.write(block)
    return size


def _status_payload(request: Request, job: dict) -> JobStatus:
    db: Database = request.app.state.db
    counts = db.chunk_counts(job["id"])
    progress = ChunkProgress(total=sum(counts.values()), **counts)
    failed = [
        FailedChunk(
            index=c["idx"], start=c["start_seconds"], end=c["end_seconds"],
            attempts=c["attempts"], error=c["error"],
        )
        for c in db.get_chunks(job["id"], status="failed")
    ]
    if job["status"] == "completed":
        fraction = 1.0
    elif progress.total:
        fraction = round(progress.done / progress.total, 3)
    else:
        fraction = 0.0

    base = f"/transcriptions/{job['id']}"
    return JobStatus(
        id=job["id"],
        filename=job["filename"],
        status=job["status"],
        duration_seconds=job["duration_seconds"],
        language=job["language"],
        language_probability=job["language_probability"],
        model=job["model"],
        chunks=progress,
        progress=fraction,
        error=job["error"],
        failed_chunks=failed,
        created_at=_iso(job["created_at"]),
        updated_at=_iso(job["updated_at"]),
        completed_at=_iso(job["completed_at"]),
        links={"self": base, "transcript": f"{base}/transcript"},
    )


def register_routes(app: FastAPI) -> None:
    @app.get("/health")
    async def health(request: Request):
        db: Database = request.app.state.db
        return {
            "status": "ok",
            "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            "active_jobs": await run_in_threadpool(db.active_job_count),
        }

    @app.post("/transcriptions", status_code=202, response_model=JobStatus)
    async def create_transcription(
        request: Request,
        file: UploadFile = File(..., description="Audio file: wav, mp3, m4a, flac, ogg, aac or webm"),
        language: str | None = Form(None, description="Optional ISO code (en, ur, hi...). Skips detection."),
    ):
        settings: Settings = request.app.state.settings
        db: Database = request.app.state.db
        storage: Storage = request.app.state.storage

        filename = Path(file.filename or "").name
        ext = Path(filename).suffix.lower()
        if ext not in settings.allowed_extensions:
            allowed = ", ".join(sorted(e.lstrip(".") for e in settings.allowed_extensions))
            raise HTTPException(415, f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}")

        if language:
            language = language.strip().lower()
            if not LANGUAGE_CODE.match(language):
                raise HTTPException(422, "language must be an ISO code like 'en' or 'ur'")

        if await run_in_threadpool(db.active_job_count) >= settings.max_active_jobs:
            raise HTTPException(503, "Too many transcriptions in progress, try again later",
                                headers={"Retry-After": "60"})

        job_id = uuid.uuid4().hex
        tmp = settings.work_dir / "uploads" / f"{job_id}{ext}"
        try:
            size = await run_in_threadpool(_save_upload, file.file, tmp, settings.max_upload_bytes)
            if size == 0:
                raise HTTPException(422, "Uploaded file is empty")

            # The extension and MIME type come from the client, so check the actual content.
            try:
                info = await run_in_threadpool(audio.probe, tmp)
            except AudioError as exc:
                raise HTTPException(422, f"Invalid audio file: {exc}") from exc

            if info.duration > settings.max_duration_seconds:
                raise HTTPException(
                    422,
                    f"Audio is {info.duration / 3600:.2f} h long, the limit is "
                    f"{settings.max_duration_seconds / 3600:g} h",
                )

            key = f"uploads/{job_id}/original{ext}"
            await run_in_threadpool(storage.put, tmp, key)
        finally:
            tmp.unlink(missing_ok=True)

        await run_in_threadpool(
            db.create_job, job_id, filename, key, size, round(info.duration, 3), language, time.time()
        )
        log.info("job %s queued: %s (%.1fs, %d bytes)", job_id, filename, info.duration, size)

        job = await run_in_threadpool(db.get_job, job_id)
        payload = await run_in_threadpool(_status_payload, request, job)
        return JSONResponse(
            status_code=202,
            content=payload.model_dump(),
            headers={"Location": payload.links["self"]},
        )

    @app.get("/transcriptions/{job_id}", response_model=JobStatus)
    async def get_status(request: Request, job_id: str):
        job = await run_in_threadpool(request.app.state.db.get_job, job_id)
        if job is None:
            raise HTTPException(404, "Transcription not found")
        return await run_in_threadpool(_status_payload, request, job)

    @app.get(
        "/transcriptions/{job_id}/transcript",
        response_model=Transcript,
        responses={200: {"content": {"text/plain": {}}}},
    )
    async def get_transcript(
        request: Request,
        job_id: str,
        format: Literal["json", "txt", "srt", "vtt"] = Query("json"),
    ):
        db: Database = request.app.state.db
        job = await run_in_threadpool(db.get_job, job_id)
        if job is None:
            raise HTTPException(404, "Transcription not found")
        if job["status"] != "completed":
            raise HTTPException(409, f"Transcript not ready, current status is '{job['status']}'")

        rows = await run_in_threadpool(db.get_segments, job_id)
        segments = [{"start": r["start_seconds"], "end": r["end_seconds"], "text": r["text"]} for r in rows]

        if format == "srt":
            return PlainTextResponse(formats.to_srt(segments), media_type="application/x-subrip")
        if format == "vtt":
            return PlainTextResponse(formats.to_vtt(segments), media_type="text/vtt")
        if format == "txt":
            return PlainTextResponse(formats.to_text(segments))
        return Transcript(
            id=job_id,
            language=job["language"],
            duration_seconds=job["duration_seconds"],
            text=job["transcript_text"] or "",
            segments=segments,
        )

    @app.post("/transcriptions/{job_id}/retry", status_code=202, response_model=JobStatus)
    async def retry(request: Request, job_id: str):
        """Re-run only the parts that failed (a single chunk, or the preparation step)."""
        db: Database = request.app.state.db
        job = await run_in_threadpool(db.get_job, job_id)
        if job is None:
            raise HTTPException(404, "Transcription not found")
        if not await run_in_threadpool(db.retry_failed, job_id, time.time()):
            raise HTTPException(409, f"Only failed transcriptions can be retried (status is '{job['status']}')")
        job = await run_in_threadpool(db.get_job, job_id)
        return await run_in_threadpool(_status_payload, request, job)
