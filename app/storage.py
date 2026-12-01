"""Where audio files live. Local disk by default, S3 for real deployments.

Workers only use put / local_copy / delete, so swapping the backend (S3,
Azure Blob, GCS) doesn't touch the pipeline code.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol

from .config import Settings


class Storage(Protocol):
    def put(self, local_path: Path, key: str) -> None:
        """Store a local file under `key`. The local file is consumed."""

    def local_copy(self, key: str) -> Iterator[Path]:
        """Context manager giving a local path for the object."""

    def delete(self, key: str) -> None: ...

    def exists(self, key: str) -> bool: ...


class LocalStorage:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"invalid storage key: {key}")
        return path

    def put(self, local_path: Path, key: str) -> None:
        dst = self._path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(local_path), dst)

    @contextmanager
    def local_copy(self, key: str) -> Iterator[Path]:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(f"object not found: {key}")
        yield path

    def delete(self, key: str) -> None:
        path = self._path(key)
        path.unlink(missing_ok=True)
        # drop the per-job folder (e.g. chunks/<job_id>/) once it's empty, but
        # leave top-level folders alone so concurrent writers don't race us
        if path.parent != self.root and path.parent.parent != self.root:
            try:
                path.parent.rmdir()
            except OSError:
                pass

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class S3Storage:
    def __init__(self, bucket: str, prefix: str, tmp_dir: Path):
        import boto3  # optional dependency, only needed for this backend

        self.s3 = boto3.client("s3")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.tmp_dir = tmp_dir
        tmp_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, local_path: Path, key: str) -> None:
        self.s3.upload_file(str(local_path), self.bucket, self._key(key))
        Path(local_path).unlink(missing_ok=True)

    @contextmanager
    def local_copy(self, key: str) -> Iterator[Path]:
        fd, tmp = tempfile.mkstemp(dir=self.tmp_dir, suffix=Path(key).suffix)
        os.close(fd)
        try:
            self.s3.download_file(self.bucket, self._key(key), tmp)
            yield Path(tmp)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=self._key(key))

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except ClientError:
            return False


def build_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("STORAGE_BACKEND=s3 needs S3_BUCKET")
        return S3Storage(settings.s3_bucket, settings.s3_prefix, settings.work_dir / "s3-tmp")
    return LocalStorage(settings.storage_dir)
