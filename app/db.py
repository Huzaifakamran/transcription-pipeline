"""SQLite persistence: job metadata, chunk queue and transcript segments.

The chunks table doubles as the work queue. Workers claim rows inside a
BEGIN IMMEDIATE transaction, so two workers never get the same chunk, and the
queue survives restarts. A claimed row carries a lease; if the worker dies the
lease runs out and someone else picks the row up again.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id                   TEXT PRIMARY KEY,
    filename             TEXT NOT NULL,
    audio_key            TEXT,
    size_bytes           INTEGER NOT NULL,
    duration_seconds     REAL,
    requested_language   TEXT,
    language             TEXT,
    language_probability REAL,
    model                TEXT,
    decode_language      TEXT,
    status               TEXT NOT NULL,      -- queued | preparing | transcribing | completed | failed
    attempts             INTEGER NOT NULL DEFAULT 0,
    next_attempt_at      REAL NOT NULL DEFAULT 0,
    lease_until          REAL NOT NULL DEFAULT 0,
    error                TEXT,
    transcript_text      TEXT,
    created_at           REAL NOT NULL,
    updated_at           REAL NOT NULL,
    completed_at         REAL,
    audio_deleted_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, next_attempt_at);

CREATE TABLE IF NOT EXISTS chunks (
    job_id          TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    idx             INTEGER NOT NULL,
    start_seconds   REAL NOT NULL,
    end_seconds     REAL NOT NULL,
    audio_key       TEXT,
    status          TEXT NOT NULL,           -- pending | processing | done | failed
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    lease_until     REAL NOT NULL DEFAULT 0,
    error           TEXT,
    updated_at      REAL NOT NULL,
    PRIMARY KEY (job_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(status, next_attempt_at);

CREATE TABLE IF NOT EXISTS segments (
    job_id        TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    chunk_idx     INTEGER NOT NULL,
    seq           INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds   REAL NOT NULL,
    text          TEXT NOT NULL,
    PRIMARY KEY (job_id, chunk_idx, seq)
);
"""

ACTIVE_STATUSES = ("queued", "preparing", "transcribing")


class Database:
    def __init__(self, path: Path):
        self.path = path

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    # ---- jobs -------------------------------------------------------------

    def create_job(self, job_id, filename, audio_key, size_bytes, duration, requested_language, now) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO jobs (id, filename, audio_key, size_bytes, duration_seconds,
                                     requested_language, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)""",
                (job_id, filename, audio_key, size_bytes, duration, requested_language, now, now),
            )

    def get_job(self, job_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def active_job_count(self) -> int:
        with self._connect() as conn:
            marks = ",".join("?" * len(ACTIVE_STATUSES))
            return conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE status IN ({marks})", ACTIVE_STATUSES
            ).fetchone()[0]

    def claim_job(self, now: float, lease_seconds: float) -> dict | None:
        """Take the oldest job that still needs preparing (convert + split)."""
        with self._tx() as conn:
            row = conn.execute(
                """SELECT * FROM jobs
                   WHERE (status = 'queued' AND next_attempt_at <= ?)
                      OR (status = 'preparing' AND lease_until <= ?)
                   ORDER BY created_at LIMIT 1""",
                (now, now),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """UPDATE jobs SET status = 'preparing', attempts = attempts + 1,
                                   lease_until = ?, updated_at = ?
                   WHERE id = ?""",
                (now + lease_seconds, now, row["id"]),
            )
            job = dict(row)
            job["attempts"] += 1
            return job

    def job_prepared(self, job_id, *, duration, language, probability, model, decode_language, chunks, now) -> None:
        """Store the chunk plan and move the job on to transcription."""
        with self._tx() as conn:
            conn.execute("DELETE FROM segments WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM chunks WHERE job_id = ?", (job_id,))
            conn.executemany(
                """INSERT INTO chunks (job_id, idx, start_seconds, end_seconds, audio_key, status, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
                [(job_id, idx, start, end, key, now) for idx, start, end, key in chunks],
            )
            conn.execute(
                """UPDATE jobs SET status = 'transcribing', duration_seconds = ?, language = ?,
                                   language_probability = ?, model = ?, decode_language = ?,
                                   error = NULL, lease_until = 0, updated_at = ?
                   WHERE id = ?""",
                (duration, language, probability, model, decode_language, now, job_id),
            )

    def job_prepare_failed(self, job_id, error, *, permanent, max_attempts, base_delay, now) -> str:
        with self._tx() as conn:
            attempts = conn.execute("SELECT attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
            if permanent or attempts >= max_attempts:
                status, retry_at = "failed", 0
            else:
                status, retry_at = "queued", now + base_delay * 2 ** (attempts - 1)
            conn.execute(
                """UPDATE jobs SET status = ?, error = ?, next_attempt_at = ?, lease_until = 0,
                                   updated_at = ?
                   WHERE id = ?""",
                (status, error, retry_at, now, job_id),
            )
            return status

    def finalize_job(self, job_id: str, now: float) -> bool:
        """Merge all chunk segments into the final transcript once every chunk
        is done. Safe to call from several workers, only one will win."""
        with self._tx() as conn:
            job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if job is None or job["status"] != "transcribing":
                return False
            unfinished = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE job_id = ? AND status != 'done'", (job_id,)
            ).fetchone()[0]
            if unfinished:
                return False
            texts = [
                r["text"]
                for r in conn.execute(
                    "SELECT text FROM segments WHERE job_id = ? ORDER BY chunk_idx, seq",
                    (job_id,),
                )
            ]
            conn.execute(
                """UPDATE jobs SET status = 'completed', transcript_text = ?, completed_at = ?,
                                   error = NULL, updated_at = ?
                   WHERE id = ?""",
                (" ".join(texts), now, now, job_id),
            )
            return True

    def retry_failed(self, job_id: str, now: float) -> bool:
        """Re-queue only what failed. Chunks that already succeeded are kept."""
        with self._tx() as conn:
            job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if job is None or job["status"] != "failed":
                return False
            has_chunks = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE job_id = ?", (job_id,)
            ).fetchone()[0]
            if has_chunks:
                conn.execute(
                    """UPDATE chunks SET status = 'pending', attempts = 0, next_attempt_at = 0,
                                         error = NULL, updated_at = ?
                       WHERE job_id = ? AND status = 'failed'""",
                    (now, job_id),
                )
                new_status = "transcribing"
            else:
                new_status = "queued"
            conn.execute(
                """UPDATE jobs SET status = ?, attempts = 0, next_attempt_at = 0, error = NULL,
                                   updated_at = ?
                   WHERE id = ?""",
                (new_status, now, job_id),
            )
            return True

    def jobs_with_expired_audio(self, cutoff: float) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, audio_key FROM jobs
                   WHERE status = 'completed' AND completed_at < ?
                     AND audio_key IS NOT NULL AND audio_deleted_at IS NULL""",
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_audio_deleted(self, job_id: str, now: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET audio_key = NULL, audio_deleted_at = ?, updated_at = ? WHERE id = ?",
                (now, now, job_id),
            )

    # ---- chunks -----------------------------------------------------------

    def claim_chunk(self, now: float, lease_seconds: float) -> dict | None:
        """Take the next chunk to transcribe, oldest job first, in chunk order."""
        with self._tx() as conn:
            row = conn.execute(
                """SELECT c.*, j.model, j.decode_language
                   FROM chunks c JOIN jobs j ON j.id = c.job_id
                   WHERE (c.status = 'pending' AND c.next_attempt_at <= ?)
                      OR (c.status = 'processing' AND c.lease_until <= ?)
                   ORDER BY j.created_at, c.idx LIMIT 1""",
                (now, now),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """UPDATE chunks SET status = 'processing', attempts = attempts + 1,
                                     lease_until = ?, updated_at = ?
                   WHERE job_id = ? AND idx = ?""",
                (now + lease_seconds, now, row["job_id"], row["idx"]),
            )
            chunk = dict(row)
            chunk["attempts"] += 1
            return chunk

    def chunk_done(self, job_id: str, idx: int, segments, now: float) -> None:
        with self._tx() as conn:
            # delete first so a retried chunk never leaves duplicate segments
            conn.execute("DELETE FROM segments WHERE job_id = ? AND chunk_idx = ?", (job_id, idx))
            conn.executemany(
                """INSERT INTO segments (job_id, chunk_idx, seq, start_seconds, end_seconds, text)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [(job_id, idx, seq, s.start, s.end, s.text) for seq, s in enumerate(segments)],
            )
            conn.execute(
                """UPDATE chunks SET status = 'done', audio_key = NULL, error = NULL,
                                     lease_until = 0, updated_at = ?
                   WHERE job_id = ? AND idx = ?""",
                (now, job_id, idx),
            )

    def chunk_failed(self, job_id, idx, error, *, max_attempts, base_delay, now) -> str:
        """Schedule a retry with exponential backoff, or give up on the chunk.
        A chunk that gives up marks the job failed, but the other chunks keep
        going so a later retry only has to redo this one."""
        with self._tx() as conn:
            attempts = conn.execute(
                "SELECT attempts FROM chunks WHERE job_id = ? AND idx = ?", (job_id, idx)
            ).fetchone()[0]
            if attempts >= max_attempts:
                conn.execute(
                    """UPDATE chunks SET status = 'failed', error = ?, lease_until = 0, updated_at = ?
                       WHERE job_id = ? AND idx = ?""",
                    (error, now, job_id, idx),
                )
                conn.execute(
                    """UPDATE jobs SET status = 'failed', error = ?, updated_at = ?
                       WHERE id = ? AND status = 'transcribing'""",
                    (f"chunk {idx} failed after {attempts} attempts: {error}", now, job_id),
                )
                return "failed"

            conn.execute(
                """UPDATE chunks SET status = 'pending', error = ?, next_attempt_at = ?,
                                     lease_until = 0, updated_at = ?
                   WHERE job_id = ? AND idx = ?""",
                (error, now + base_delay * 2 ** (attempts - 1), now, job_id, idx),
            )
            return "pending"

    def chunk_counts(self, job_id: str) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM chunks WHERE job_id = ? GROUP BY status", (job_id,)
            ).fetchall()
        return {r["status"]: r["n"] for r in rows}

    def get_chunks(self, job_id: str, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM chunks WHERE job_id = ?"
        params: tuple = (job_id,)
        if status:
            sql += " AND status = ?"
            params += (status,)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY idx", params)]

    def get_segments(self, job_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT start_seconds, end_seconds, text FROM segments
                   WHERE job_id = ? ORDER BY chunk_idx, seq""",
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]
