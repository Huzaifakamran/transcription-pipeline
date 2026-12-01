"""Background workers.

A job goes through two kinds of tasks:

1. prepare    - convert the upload to 16 kHz mono wav, detect the language,
                pick the model and split the audio into <= 10 min chunks.
2. transcribe - one task per chunk. Each chunk is retried on its own with
                exponential backoff. When the last chunk finishes, the segments
                are merged into the final transcript.

Run inside the API process (RUN_WORKERS=true, the default) or on its own with
`python -m app.worker`.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time

from . import audio
from .audio import AudioError
from .config import Settings
from .db import Database
from .storage import Storage, build_storage
from .transcriber import Segment, Transcriber, WhisperTranscriber, choose_model

log = logging.getLogger(__name__)


def shift_segments(segments: list[Segment], offset: float, chunk_end: float) -> list[Segment]:
    """Chunk timestamps start at 0. Move them onto the original audio's timeline."""
    shifted = []
    for s in segments:
        if s.start + offset >= chunk_end:
            continue  # starts after the audio ends, so it can't be real speech
        start = round(s.start + offset, 3)
        end = round(min(max(s.end + offset, start), chunk_end), 3)
        shifted.append(Segment(start, end, s.text))
    return shifted


class Worker:
    def __init__(self, settings: Settings, db: Database, storage: Storage, transcriber: Transcriber):
        self.settings = settings
        self.db = db
        self.storage = storage
        self.transcriber = transcriber
        self._last_cleanup = 0.0
        self._cleanup_lock = threading.Lock()

    def run_once(self) -> bool:
        """Do one task. Returns False if the queue had nothing ready."""
        now = time.time()
        job = self.db.claim_job(now, self.settings.lease_seconds)
        if job:
            self.prepare(job)
            return True
        chunk = self.db.claim_chunk(now, self.settings.lease_seconds)
        if chunk:
            self.transcribe(chunk)
            return True
        return False

    def run_until_idle(self) -> None:
        while self.run_once():
            pass

    # ---- prepare ----------------------------------------------------------

    def prepare(self, job: dict) -> None:
        job_id = job["id"]
        work = self.settings.work_dir / job_id
        work.mkdir(parents=True, exist_ok=True)
        stored: list[str] = []
        try:
            wav = work / "normalized.wav"
            with self.storage.local_copy(job["audio_key"]) as original:
                audio.normalize(original, wav)

            duration = audio.wav_duration(wav)
            if duration <= 0:
                raise AudioError("audio is empty")
            if duration > self.settings.max_duration_seconds + 1:
                raise AudioError("audio is longer than the allowed maximum")

            requested = job["requested_language"]
            guess = None if requested else self.transcriber.detect_language(wav)
            choice = choose_model(self.settings, requested, guess)

            silences = audio.detect_silences(wav, duration)
            plan = audio.plan_chunks(
                duration, self.settings.chunk_seconds, silences, self.settings.silence_search_seconds
            )
            chunk_files = audio.split_wav(wav, plan, work / "chunks")

            chunks = []
            for idx, ((start, end), path) in enumerate(zip(plan, chunk_files)):
                key = f"chunks/{job_id}/{idx:04d}.wav"
                self.storage.put(path, key)
                stored.append(key)
                chunks.append((idx, start, end, key))

            self.db.job_prepared(
                job_id,
                duration=round(duration, 3),
                language=requested or guess.language,
                probability=None if requested else round(guess.probability, 3),
                model=choice.model,
                decode_language=choice.language,
                chunks=chunks,
                now=time.time(),
            )
            log.info(
                "job %s prepared: %.1fs, language=%s, model=%s, %d chunk(s)",
                job_id, duration, requested or guess.language, choice.model, len(chunks),
            )
        except Exception as exc:
            for key in stored:
                self._delete_quietly(key)
            permanent = isinstance(exc, AudioError)
            if permanent:
                log.warning("job %s rejected: %s", job_id, exc)
            else:
                log.exception("job %s preparation failed (attempt %d)", job_id, job["attempts"])
            self.db.job_prepare_failed(
                job_id,
                str(exc),
                permanent=permanent,
                max_attempts=self.settings.max_attempts,
                base_delay=self.settings.retry_base_delay,
                now=time.time(),
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # ---- transcribe -------------------------------------------------------

    def transcribe(self, chunk: dict) -> None:
        job_id, idx = chunk["job_id"], chunk["idx"]
        try:
            with self.storage.local_copy(chunk["audio_key"]) as path:
                segments = self.transcriber.transcribe(path, chunk["model"], chunk["decode_language"])
        except Exception as exc:
            status = self.db.chunk_failed(
                job_id,
                idx,
                f"{type(exc).__name__}: {exc}",
                max_attempts=self.settings.max_attempts,
                base_delay=self.settings.retry_base_delay,
                now=time.time(),
            )
            log.warning("job %s chunk %d failed (attempt %d) -> %s: %s",
                        job_id, idx, chunk["attempts"], status, exc)
            return

        segments = shift_segments(segments, chunk["start_seconds"], chunk["end_seconds"])
        self.db.chunk_done(job_id, idx, segments, time.time())
        # the chunk audio was only needed for this step
        self._delete_quietly(chunk["audio_key"])
        log.info("job %s chunk %d done (%d segments)", job_id, idx, len(segments))

        if self.db.finalize_job(job_id, time.time()):
            log.info("job %s completed", job_id)

    # ---- housekeeping -----------------------------------------------------

    def cleanup_if_due(self, every_seconds: float = 600) -> None:
        """Delete original uploads that are past the retention period."""
        if self.settings.retention_hours <= 0:
            return
        with self._cleanup_lock:
            now = time.time()
            if now - self._last_cleanup < every_seconds:
                return
            self._last_cleanup = now
        cutoff = now - self.settings.retention_hours * 3600
        for job in self.db.jobs_with_expired_audio(cutoff):
            self._delete_quietly(job["audio_key"])
            self.db.mark_audio_deleted(job["id"], now)
            log.info("job %s: original audio removed (retention)", job["id"])

    def _delete_quietly(self, key: str | None) -> None:
        if not key:
            return
        try:
            self.storage.delete(key)
        except Exception:
            log.warning("could not delete %s", key, exc_info=True)


class WorkerPool:
    """N threads pulling from the queue. The count caps how many chunks are
    transcribed at once, which is what protects the machine from overload."""

    def __init__(self, worker: Worker, size: int, poll_interval: float):
        self.worker = worker
        self.size = max(1, size)
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._stop.clear()
        for i in range(self.size):
            t = threading.Thread(target=self._loop, name=f"transcriber-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float | None = None) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout)
        self._threads.clear()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                busy = self.worker.run_once()
                if not busy:
                    self.worker.cleanup_if_due()
            except Exception:
                log.exception("worker loop error")
                busy = False
            if not busy:
                self._stop.wait(self.poll_interval)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    db = Database(settings.db_path)
    db.init()
    worker = Worker(settings, db, build_storage(settings), WhisperTranscriber(settings))
    pool = WorkerPool(worker, settings.worker_count, settings.poll_interval)
    pool.start()
    log.info("worker pool started with %d thread(s)", pool.size)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pool.stop(timeout=10)


if __name__ == "__main__":
    main()
