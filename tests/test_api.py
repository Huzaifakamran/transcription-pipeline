import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from tests.conftest import FakeTranscriber, make_audio, upload, wait_for


def drain(client):
    client.app.state.worker.run_until_idle()


# ---- validation -----------------------------------------------------------

def test_rejects_unsupported_extension(client, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    r = upload(client, path)
    assert r.status_code == 415


def test_rejects_file_that_is_not_really_audio(client, tmp_path):
    path = tmp_path / "song.mp3"
    path.write_bytes(b"\x00\x01garbage" * 500)
    r = upload(client, path)
    assert r.status_code == 422
    assert "Invalid audio" in r.json()["detail"]


def test_rejects_empty_file(client, tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    assert upload(client, path).status_code == 422


def test_rejects_audio_over_duration_cap(client, tmp_path):
    # cap is 60s in the test settings (4h in the real config)
    path = make_audio(tmp_path / "long.mp3", [("tone", 65)])
    r = upload(client, path)
    assert r.status_code == 422
    assert "limit" in r.json()["detail"]


def test_rejects_bad_language_code(client, tmp_path):
    path = make_audio(tmp_path / "a.wav", [("tone", 2)])
    assert upload(client, path, language="english!").status_code == 422


def test_rejects_oversized_upload(settings, fake, tmp_path):
    small = replace(settings, max_upload_mb=1)
    path = make_audio(tmp_path / "big.wav", [("tone", 15)])  # ~1.3 MB of 44.1k pcm
    with TestClient(create_app(small, transcriber=fake)) as c:
        assert upload(c, path).status_code == 413


def test_unknown_job_is_404(client):
    assert client.get("/transcriptions/nope").status_code == 404
    assert client.get("/transcriptions/nope/transcript").status_code == 404


# ---- pipeline -------------------------------------------------------------

def test_full_pipeline_with_timestamps(client, settings, tmp_path):
    # 25s with a pause at 8.5-9.5s: the first cut should land in the pause
    path = make_audio(tmp_path / "talk.mp3", [("tone", 8.5), ("silence", 1), ("tone", 15.5)])
    r = upload(client, path)
    assert r.status_code == 202
    job = r.json()
    assert job["status"] == "queued"
    assert r.headers["location"] == f"/transcriptions/{job['id']}"

    assert client.get(f"/transcriptions/{job['id']}/transcript").status_code == 409

    drain(client)

    status = client.get(f"/transcriptions/{job['id']}").json()
    assert status["status"] == "completed"
    assert status["progress"] == 1.0
    assert status["language"] == "en"
    assert status["model"] == settings.english_model
    assert status["chunks"]["total"] == 3
    assert status["chunks"]["done"] == 3

    chunks = client.app.state.db.get_chunks(job["id"])
    assert chunks[0]["end_seconds"] == pytest.approx(9.0, abs=0.15)  # snapped into the pause
    assert all(c["end_seconds"] - c["start_seconds"] <= 10 for c in chunks)

    transcript = client.get(f"/transcriptions/{job['id']}/transcript").json()
    segments = transcript["segments"]
    starts = [s["start"] for s in segments]
    assert starts == sorted(starts)
    # second chunk's first segment is offset by where that chunk starts
    first_of_chunk1 = next(s for s in segments if s["text"].startswith("chunk 1 "))
    assert first_of_chunk1["start"] == pytest.approx(chunks[1]["start_seconds"], abs=0.01)
    assert segments[-1]["end"] == pytest.approx(25, abs=0.1)
    assert transcript["text"].startswith("chunk 0 at 0 chunk 0 at 5 chunk 1 at 0")

    # temporary chunk audio is gone, the original upload is kept
    storage = client.app.state.storage
    assert all(not storage.exists(f"chunks/{job['id']}/{i:04d}.wav") for i in range(3))
    assert storage.exists(f"uploads/{job['id']}/original.mp3")


def test_transcript_formats(client, tmp_path):
    job = upload(client, make_audio(tmp_path / "a.flac", [("tone", 12)])).json()
    drain(client)
    base = f"/transcriptions/{job['id']}/transcript"

    srt = client.get(base, params={"format": "srt"})
    assert srt.status_code == 200
    assert srt.text.startswith("1\n00:00:00,000 --> 00:00:05,000\nchunk 0 at 0")

    vtt = client.get(base, params={"format": "vtt"}).text
    assert vtt.startswith("WEBVTT")

    txt = client.get(base, params={"format": "txt"}).text
    assert txt.splitlines()[0] == "[00:00:00.000 - 00:00:05.000] chunk 0 at 0"

    assert client.get(base, params={"format": "docx"}).status_code == 422


def test_requested_language_skips_detection_and_picks_model(client, settings, tmp_path, fake):
    job = upload(client, make_audio(tmp_path / "a.wav", [("tone", 3)]), language="ur").json()
    drain(client)
    status = client.get(f"/transcriptions/{job['id']}").json()
    assert status["language"] == "ur"
    assert status["model"] == settings.multilingual_model
    assert fake.calls == [(0, settings.multilingual_model, "ur")]


def test_failed_chunk_is_retried_automatically(client, tmp_path, fake):
    fake.failures = {1: 2}  # chunk 1 fails twice, works on the 3rd attempt
    job = upload(client, make_audio(tmp_path / "a.wav", [("tone", 25)])).json()
    drain(client)

    assert client.get(f"/transcriptions/{job['id']}").json()["status"] == "completed"
    attempts = {c["idx"]: c["attempts"] for c in client.app.state.db.get_chunks(job["id"])}
    assert attempts == {0: 1, 1: 3, 2: 1}


def test_chunk_that_keeps_failing_can_be_retried_alone(client, tmp_path, fake):
    fake.failures = {1: 10}
    job_id = upload(client, make_audio(tmp_path / "a.wav", [("tone", 25)])).json()["id"]
    drain(client)

    status = client.get(f"/transcriptions/{job_id}").json()
    assert status["status"] == "failed"
    assert status["chunks"] == {"total": 3, "done": 2, "pending": 0, "processing": 0, "failed": 1}
    assert [c["index"] for c in status["failed_chunks"]] == [1]
    assert "chunk 1 failed after 3 attempts" in status["error"]
    # the failed chunk's audio is kept so it can be retried
    assert client.app.state.storage.exists(f"chunks/{job_id}/0001.wav")

    fake.failures = {}
    fake.calls.clear()
    assert client.post(f"/transcriptions/{job_id}/retry").status_code == 202
    drain(client)

    assert client.get(f"/transcriptions/{job_id}").json()["status"] == "completed"
    assert [idx for idx, _, _ in fake.calls] == [1]  # chunks 0 and 2 were not redone


def test_retry_only_allowed_for_failed_jobs(client, tmp_path):
    job_id = upload(client, make_audio(tmp_path / "a.wav", [("tone", 2)])).json()["id"]
    assert client.post(f"/transcriptions/{job_id}/retry").status_code == 409


def test_stuck_chunk_is_picked_up_again_after_lease_expires(client, settings, tmp_path):
    db = client.app.state.db
    job_id = upload(client, make_audio(tmp_path / "a.wav", [("tone", 5)])).json()["id"]
    now = time.time()
    assert db.claim_job(now, settings.lease_seconds)["id"] == job_id  # a worker grabs it, then dies
    assert db.claim_job(now, settings.lease_seconds) is None  # still leased
    reclaimed = db.claim_job(now + settings.lease_seconds + 1, settings.lease_seconds)
    assert reclaimed["id"] == job_id
    assert reclaimed["attempts"] == 2


def test_retention_removes_original_audio(client, settings, tmp_path):
    job_id = upload(client, make_audio(tmp_path / "a.wav", [("tone", 2)])).json()["id"]
    drain(client)
    worker = client.app.state.worker
    worker.settings = replace(settings, retention_hours=1)
    with client.app.state.db._connect() as conn:
        conn.execute("UPDATE jobs SET completed_at = completed_at - 7200 WHERE id = ?", (job_id,))
    worker.cleanup_if_due(every_seconds=0)
    assert not client.app.state.storage.exists(f"uploads/{job_id}/original.wav")
    assert client.app.state.db.get_job(job_id)["audio_deleted_at"] is not None


def test_backpressure_when_queue_is_full(settings, fake, tmp_path):
    with TestClient(create_app(replace(settings, max_active_jobs=1), transcriber=fake)) as c:
        path = make_audio(tmp_path / "a.wav", [("tone", 2)])
        assert upload(c, path).status_code == 202
        r = upload(c, path)
        assert r.status_code == 503
        assert r.headers["retry-after"] == "60"


def test_concurrent_uploads_with_background_workers(settings, tmp_path):
    fake = FakeTranscriber()
    live = replace(settings, run_workers=True, worker_count=3)
    files = [make_audio(tmp_path / f"f{i}.wav", [("tone", 12 + i)]) for i in range(6)]

    with TestClient(create_app(live, transcriber=fake)) as c:
        with ThreadPoolExecutor(max_workers=6) as pool:
            responses = list(pool.map(lambda p: upload(c, p), files))
        assert all(r.status_code == 202 for r in responses)
        ids = [r.json()["id"] for r in responses]
        assert len(set(ids)) == 6

        for job_id, path in zip(ids, files):
            status = wait_for(c, job_id)
            assert status["status"] == "completed"
            assert status["filename"] == path.name
            assert status["chunks"]["total"] == 2
