# Audio Transcription Pipeline

A small FastAPI service that takes an audio file (WAV, MP3, M4A, FLAC, OGG, AAC, WebM), transcribes it with Whisper and returns the text with start/end timestamps for every segment. Long recordings (up to 4 hours) are split into chunks and processed through a queue with retries.

## How it works

```
upload ──> validate ──> store original ──> queue job
                                              │
                                    ┌─────────▼─────────┐
                                    │  prepare (worker) │  ffmpeg -> 16 kHz mono wav
                                    │                   │  detect language -> pick model
                                    │                   │  split into <= 10 min chunks
                                    └─────────┬─────────┘
                                              │ one queue entry per chunk
                          ┌───────────────────┼───────────────────┐
                    transcribe chunk 0  transcribe chunk 1  ...  transcribe chunk N
                    (retry w/ backoff)  (retry w/ backoff)       (retry w/ backoff)
                          └───────────────────┼───────────────────┘
                                              │ all chunks done
                                     merge in order -> transcript + timestamps
```

1. **Upload & validation** – the API checks the extension, the size (500 MB by default) and then runs `ffprobe` on the file, because the extension and MIME type are only what the client claims. Files that aren't audio are rejected with 422, and so is anything longer than 4 hours.
2. **Normalisation** – every format is converted with ffmpeg to 16 kHz mono 16-bit WAV, which is what Whisper works on. After this step the rest of the pipeline doesn't care what format came in.
3. **Language & model selection** – the language is detected from three samples (start, middle, end) that contain speech. English goes to the English-only Whisper model (`small.en`), which is more accurate than the multilingual model of the same size. Other languages go to the multilingual model. If detection isn't confident (mixed Urdu/English, for example) the language isn't forced and it's detected again for each chunk. The client can also pass `language=en` to skip detection.

   Spoken Urdu and Hindi sound almost the same, and Whisper often labels Urdu speech as Hindi and writes it in Devanagari script. So a detected `hi` is mapped to `ur` by default (`LANGUAGE_REMAP=hi:ur`, set it to `none` to turn this off). I found this testing with a real Urdu WhatsApp voice note: before the mapping it came back in Hindi script, after it in Urdu.
4. **Chunking** – audio is split into chunks of at most 10 minutes. Whisper is more likely to hallucinate or start repeating itself on long inputs, and small chunks can be retried on their own. A hard cut every 10 minutes can land in the middle of a word, so each cut is pulled back to the middle of the longest pause in the 30 seconds before the limit (ffmpeg `silencedetect`). The WAV is split by copying samples, so the boundaries are exact.
5. **Queue & retries** – each chunk is a row in a SQLite-backed queue. Worker threads claim rows in a transaction, so two workers never take the same chunk. A failed chunk is retried with exponential backoff (5 s, 10 s, ...) up to 3 attempts. If it still fails, the chunk and job are marked `failed` with the error, the other chunks still finish, and `POST /transcriptions/{id}/retry` re-runs only the failed chunk. Claimed rows have a lease, so if a worker crashes its chunk is picked up again.
6. **Timestamps & merge** – Whisper's segment timestamps are relative to the chunk, so the chunk's start offset is added to put them back on the original timeline. When the last chunk finishes, the segments are joined in chunk order into the final transcript.
7. **Cleanup** – chunk files are deleted as soon as their chunk is transcribed (a failed chunk's file is kept so it can be retried). Original uploads are deleted after a retention period (72 h by default).

Whisper runs through [faster-whisper](https://github.com/SYSTRAN/faster-whisper). It uses the same OpenAI Whisper weights, but runs faster and uses less memory, which matters on CPU. Voice activity detection is on, and `condition_on_previous_text` is off, so a bad segment can't snowball into repeated text.

## Running it

You need Python 3.11+ and ffmpeg on the PATH (`winget install ffmpeg`, `brew install ffmpeg` or `apt install ffmpeg`).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Interactive API docs: http://localhost:8000/docs

The Whisper models are downloaded on first use. With the defaults that's `base` (detection) and `small.en` / `small` (transcription). Bigger models are more accurate but slower, so for a quick try on a CPU set `ENGLISH_MODEL=base.en`. Urdu needs a bigger model than English for good results: `small` gets the gist, but `MULTILINGUAL_MODEL=medium` or `large-v3` (best on a GPU, `WHISPER_DEVICE=cuda`) is noticeably better.

With Docker:

```bash
docker build -t audio-transcription-pipeline .
docker run -p 8000:8000 -v transcription-data:/data -v whisper-models:/models audio-transcription-pipeline
```

The worker pool runs inside the API process by default. To run workers separately, start the API with `RUN_WORKERS=false` and run `python -m app.worker` on the same machine.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/transcriptions` | Upload audio (multipart `file`, optional `language`). Returns `202` with a job id. |
| `GET` | `/transcriptions/{id}` | Status, progress, detected language, failed chunks. |
| `GET` | `/transcriptions/{id}/transcript?format=json\|txt\|srt\|vtt` | Final transcript with timestamps. `409` until it's ready. |
| `POST` | `/transcriptions/{id}/retry` | Re-run only the failed parts of a failed job. |
| `GET` | `/health` | Liveness, ffmpeg check, number of active jobs. |

```bash
curl -F "file=@meeting.mp3" http://localhost:8000/transcriptions
# {"id": "1ab2...", "status": "queued", "duration_seconds": 61.634, ...}

curl http://localhost:8000/transcriptions/1ab2...
# {"status": "transcribing", "language": "en", "model": "small.en",
#  "chunks": {"total": 4, "done": 2, "pending": 1, "processing": 1, "failed": 0}, "progress": 0.5, ...}

curl http://localhost:8000/transcriptions/1ab2.../transcript
```

```json
{
  "id": "1ab2...",
  "language": "en",
  "duration_seconds": 61.634,
  "text": "Good morning everyone, and welcome to the weekly operations review. Today we will go through three topics. ...",
  "segments": [
    {"start": 0.0, "end": 4.8, "text": "Good morning everyone, and welcome to the weekly operations review."},
    {"start": 4.8, "end": 7.68, "text": "Today we will go through three topics."},
    {"start": 15.307, "end": 20.467, "text": "And third, the new safety training program that starts next week."}
  ]
}
```

That output is from a real run: a 62-second recording, chunked every 20 seconds for the test. The third segment starts at 15.307 s because that's where the second chunk begins after the cut was moved into a pause.

Errors use normal status codes: `415` unsupported type, `413` too large, `422` not audio / too long / bad language code, `404` unknown id, `409` not ready, `503` (with `Retry-After`) when too many jobs are already queued.

## Configuration

All settings are in `app/config.py` and can be overridden with environment variables (see `.env.example`).

| Variable | Default | |
|---|---|---|
| `MAX_UPLOAD_MB` | 500 | Upload size limit |
| `MAX_DURATION_SECONDS` | 14400 | 4 hours, longer audio is rejected |
| `CHUNK_SECONDS` | 600 | Max chunk length |
| `SILENCE_SEARCH_SECONDS` | 30 | How far back from a cut to look for a pause |
| `WORKER_COUNT` | 2 | Chunks transcribed in parallel |
| `MAX_ATTEMPTS` / `RETRY_BASE_DELAY` | 3 / 5 s | Retry policy, delay doubles each attempt |
| `MAX_ACTIVE_JOBS` | 100 | Above this, uploads get 503 |
| `ENGLISH_MODEL` / `MULTILINGUAL_MODEL` / `DETECTION_MODEL` | small.en / small / base | Whisper model names |
| `LANGUAGE_REMAP` | hi:ur | Map detected languages, `none` to disable |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | auto / int8 | `cuda` + `float16` on GPU |
| `STORAGE_BACKEND` | local | `s3` with `S3_BUCKET` (needs `pip install boto3`) |
| `RETENTION_HOURS` | 72 | When original uploads are deleted (0 = keep) |
| `DATA_DIR` | data | SQLite db, local storage and temp files |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests generate audio with ffmpeg and swap Whisper for a fake transcriber, so they run in a few seconds without downloading any models. They cover format handling (wav/mp3/flac/m4a/ogg), validation and rejections, chunk planning and pause snapping, timestamp offsets, automatic retries, retrying a single failed chunk, lease expiry, retention cleanup, back-pressure, and concurrent uploads with the background worker pool.

## Project layout

```
app/
  api.py          FastAPI routes, upload validation
  audio.py        ffprobe/ffmpeg helpers, chunk planning, wav splitting
  transcriber.py  language detection, model routing, Whisper wrapper
  worker.py       prepare / transcribe / merge steps, worker pool
  db.py           SQLite: jobs, chunk queue, segments
  storage.py      local disk or S3
  formats.py      SRT / VTT / text output
  config.py       settings from env vars
tests/
```

## Trade-offs and what I'd change for production

- **SQLite as the queue** keeps this runnable with one command and no extra services, and the queue still survives restarts. It only works on one machine, though. For several worker machines I'd move metadata and transcripts to Postgres and the queue to Redis/Celery or SQS. Only `db.py` would change.
- **Storage** – the S3 backend uses the same interface as local disk. It hasn't been run against a real bucket here, only local storage is tested.
- **Workers** are threads inside the API process by default. In production I'd run them as separate containers on GPU machines and scale them on queue length.
- **Mixed-language audio** (Urdu/English, Hindi/English) is the weak spot of stock Whisper. The model routing is the place to plug in a fine-tuned model for that.
- Missing for a real deployment: authentication and rate limiting per client, a webhook when a job finishes, and metrics (queue depth, real-time factor, failure rate).
