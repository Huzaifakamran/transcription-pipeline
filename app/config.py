from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"})


@dataclass(frozen=True)
class Settings:
    """All runtime settings. Every field can be overridden with an env var of
    the same name in upper case, e.g. CHUNK_SECONDS=300."""

    data_dir: Path = Path("data")

    # upload validation
    max_upload_mb: int = 500
    max_duration_seconds: int = 4 * 60 * 60  # hard cap, longer files are rejected
    allowed_extensions: frozenset = DEFAULT_EXTENSIONS
    max_active_jobs: int = 100  # back-pressure: return 503 above this

    # chunking
    chunk_seconds: int = 10 * 60
    silence_search_seconds: int = 30  # look this far back from a cut for a pause

    # queue / workers
    run_workers: bool = True  # run the worker pool inside the API process
    worker_count: int = 2
    max_attempts: int = 3
    retry_base_delay: float = 5.0  # seconds, doubled on every attempt
    lease_seconds: int = 60 * 60  # a claimed task is re-queued if not finished by then
    poll_interval: float = 1.0

    # model selection
    english_model: str = "small.en"
    multilingual_model: str = "small"
    detection_model: str = "base"
    language_min_probability: float = 0.7
    # Spoken Urdu and Hindi are close to the same language, and Whisper often
    # labels Urdu speech as "hi" and writes it in Devanagari. Detected
    # languages are mapped through this list ("from:to,from:to").
    language_remap: str = "hi:ur"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"

    # storage
    storage_backend: str = "local"  # "local" or "s3"
    s3_bucket: str = ""
    s3_prefix: str = ""
    retention_hours: int = 72  # original uploads are deleted this long after completion (0 = keep)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def language_remap_map(self) -> dict[str, str]:
        pairs = (p.split(":", 1) for p in self.language_remap.split(",") if ":" in p)
        return {src.strip().lower(): dst.strip().lower() for src, dst in pairs if src.strip() and dst.strip()}

    @property
    def db_path(self) -> Path:
        return self.data_dir / "transcriptions.db"

    @property
    def storage_dir(self) -> Path:
        return self.data_dir / "storage"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @classmethod
    def from_env(cls) -> Settings:
        overrides = {}
        for f in fields(cls):
            raw = os.getenv(f.name.upper())
            if raw is None or raw.strip() == "":
                continue
            overrides[f.name] = _cast(raw.strip(), f.default)
        return cls(**overrides)


def _cast(raw: str, default):
    if isinstance(default, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        return Path(raw)
    if isinstance(default, frozenset):
        return frozenset("." + ext.strip().lower().lstrip(".") for ext in raw.split(",") if ext.strip())
    return raw
