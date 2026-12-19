# Whisper Transcriber Pro XL — Research Edition

[![CI](https://github.com/hedobriggs/Whisper-Transcriber-Pro-XL/actions/workflows/ci.yml/badge.svg)](https://github.com/hedobriggs/Whisper-Transcriber-Pro-XL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)

Private, offline transcription for research recordings: interviews, focus groups and consumer panels.
Upload an audio or video file, get a timestamped transcript with speaker labels, check it against the
audio in a review editor, and export it for a client report or qualitative analysis software.
**Recordings never leave the machine it runs on.**

Built for UK research teams (universities, market research agencies, charities) who can't send
participant audio to a cloud service and still need an audit trail of what the AI wrote and what a
human corrected.

| Upload | Review editor |
| --- | --- |
| ![Upload screen](docs/screenshots/upload.png) | ![Review editor with speaker labels and flagged passages](docs/screenshots/review-editor.png) |

<sub>Screenshots show the real UI with a short sample transcript.</sub>

## Features

- **Speech recognition** with Whisper via [faster-whisper](https://github.com/SYSTRAN/faster-whisper): `tiny`, `base`, `small`, `large-v3-turbo` and `large-v3`, with word-level timestamps and confidence.
- **Hallucination flags:** passages with low-confidence words, likely silence, or stock Whisper artefacts ("thanks for watching") are marked for a human to check.
- **Speaker labels** with [pyannote](https://github.com/pyannote/pyannote-audio) (optional install), with focus-group (`Moderator`, `R1`, `R2`…) and interview role templates.
- **Background jobs** in a worker thread, saved by project in SQLite, so long recordings don't time out the browser. Interrupted jobs resume on restart.
- **Audio-synced review editor:** click a timestamp to play from there, edit text in place, rename or merge speakers, then sign off.
- **Exports:** Word (.docx, optional house template), plain text, SRT, VTT, CSV, MAXQDA, and a one-page AI disclosure sheet.
- **Accountability:** named user accounts (admin / member), SHA-256 hashes of the recording and of each transcript version, and an append-only audit log of every upload, edit, sign-off and export.
- **Monitoring:** Prometheus metrics at `/metrics` (jobs, speed, queue, GPU, web requests) and a ready-made Grafana dashboard, either with Docker Compose or all in one container for RunPod.

## Architecture

```mermaid
flowchart LR
    B[Browser] -->|upload, review, export| F[Flask app<br/>app.py]
    F --> S[(SQLite + files<br/>store.py, DATA_DIR)]
    F -->|queue job| W[Worker thread<br/>jobs.py]
    W --> A[Audio clean-up<br/>audio.py: ffmpeg, noisereduce]
    A --> E[Speech to text<br/>engine.py: faster-whisper]
    E --> D[Speaker labels<br/>diarize.py: pyannote, optional]
    D --> S
    F --> X[Exports<br/>exports.py]
    F --> R[Edits + diff<br/>review.py]
    F -->|/metrics| P[Prometheus] --> G[Grafana]
```

| File | Role |
| --- | --- |
| `app.py` | Flask routes, login, upload, review, export, user admin |
| `jobs.py` | Background queue: enhance → transcribe → diarize → save |
| `engine.py` | faster-whisper wrapper, segments, word timings, flags |
| `diarize.py` | pyannote pipeline and role-label templates |
| `review.py` | Applies reviewer edits and records what changed |
| `exports.py` | DOCX, TXT, SRT, VTT, CSV, MAXQDA, AI disclosure sheet |
| `store.py` | SQLite: users, projects, jobs, audit log, hashes |

## Run it

You need Python 3.11+ and [ffmpeg](https://ffmpeg.org/).

```bash
git clone https://github.com/hedobriggs/Whisper-Transcriber-Pro-XL.git
cd Whisper-Transcriber-Pro-XL
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                 # add requirements-diarization.txt for speaker labels
export APP_PASSWORD='choose-a-long-password'    # first-run password for the "admin" account
export SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python3 app.py
```

Open http://127.0.0.1:5000 and sign in as `admin`. Add more users under **Users**.
The first transcription downloads the chosen Whisper model, so it needs internet once.

On a laptop, start with the `base` or `small` model; `large-v3` is most accurate but slow without a GPU.
There's a step-by-step guide for a Mac in [docs/run-on-mac.md](docs/run-on-mac.md).

### With Docker (app + Prometheus + Grafana)

Put `APP_PASSWORD`, `SECRET_KEY` and `GRAFANA_ADMIN_PASSWORD` in a `.env` file, then:

```bash
docker compose up --build
```

App on http://127.0.0.1:5000, Prometheus on :9090, Grafana on :3000 with the Prometheus data source and the transcriber dashboard already set up.

### On RunPod (one GPU container with Prometheus and Grafana inside)

`Dockerfile.runpod` builds one image that runs the app, Prometheus and Grafana together, with ports set by
`APP_PORT`, `GRAFANA_PORT` and `PROMETHEUS_PORT`. Step-by-step guide: [docs/run-on-runpod.md](docs/run-on-runpod.md).

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `APP_PASSWORD` | random, printed at start-up | Password for the first `admin` account |
| `SECRET_KEY` | random per start | Keeps people signed in across restarts |
| `APP_PORT` | `5000` | Port the app listens on |
| `DATA_DIR` | `./data` | Where recordings, transcripts and the audit log are stored |
| `MAX_UPLOAD_MB` | `2048` | Largest upload accepted |
| `WHISPER_DEVICE` | `auto` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `default` | e.g. `int8` for smaller, faster CPU models |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | Hugging Face id or a local folder for offline installs |
| `HF_TOKEN` | none | Needed once to download the pyannote model |
| `DOCX_TEMPLATE` | none | A .docx with your house style for Word exports |

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests
```

The tests replace the Whisper model with a fake one, so they run in seconds with no model download.
GitHub Actions runs them on Python 3.11 and 3.13 and builds the Docker image on every push and pull request.

## Compliance

[docs/compliance/DPIA-template.md](docs/compliance/DPIA-template.md) is a starting point for a Data Protection Impact Assessment.
The AI disclosure sheet is under **Export** in the review editor.

## Limitations

- Single-machine app: one worker processes one job at a time.
- Accuracy depends on the model and the recording; always review flagged passages before use.
- Speaker labels need the optional pyannote install (about 1 GB with PyTorch) and a one-off Hugging Face token.

## Changelog and licence

See [CHANGELOG.md](CHANGELOG.md). Released under the [MIT License](LICENSE).
