# Whisper Transcriber Pro XL

Private, offline transcription for research recordings. Upload an MP3, MP4 or other audio/video file, get a timestamped transcript with speaker labels, check it against the audio, and export it for your client or QDA software. Recordings never leave the machine.

## Features

- Whisper speech recognition via faster-whisper: tiny to large-v3, with silence filtering and flags for likely invented text
- Speaker labels with pyannote, including focus-group (Moderator, R1, R2…) and interview role templates
- Background jobs, saved by project
- Review editor: click a timestamp to play, edit text in place, rename or merge speakers, sign off
- Exports: Word, plain text, SRT, VTT, CSV, MAXQDA, plus a one-page AI disclosure sheet
- Named user accounts, SHA-256 hashes and an append-only audit log of every upload, edit, sign-off and export

## Run it

```bash
pip install -r requirements.txt                 # add requirements-diarization.txt for speaker labels
export APP_PASSWORD='choose-a-long-password'    # first-run password for the "admin" account
export SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python3 app.py
```

Open http://127.0.0.1:5000 and sign in as `admin`. Add more users under **Users**.

With Docker, put `APP_PASSWORD`, `SECRET_KEY` and `GRAFANA_ADMIN_PASSWORD` in a `.env` file and run `docker compose up --build`.

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `APP_PASSWORD` | random, printed at start-up | Password for the first `admin` account |
| `SECRET_KEY` | random per start | Keeps people signed in across restarts |
| `DATA_DIR` | `./data` | Where recordings, transcripts and the audit log are stored |
| `MAX_UPLOAD_MB` | `2048` | Largest upload accepted |
| `WHISPER_DEVICE` | `auto` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `default` | e.g. `int8` for smaller, faster CPU models |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | Hugging Face id or a local folder for offline installs |
| `HF_TOKEN` | none | Needed once to download the pyannote model |
| `DOCX_TEMPLATE` | none | A .docx with your house style for Word exports |

## Compliance

See [docs/compliance/DPIA-template.md](docs/compliance/DPIA-template.md) for a DPIA starting point. The AI disclosure sheet is under **Export** in the review editor.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests
```
