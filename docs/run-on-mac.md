# Run it on a Mac laptop

Tested target: an Intel MacBook Air (i5, 8 GB RAM). Apple Silicon Macs work the same way.
This runs the app directly with Python, without Docker, which uses less memory.

## 1. Install the tools (once)

Open **Terminal** and install [Homebrew](https://brew.sh) if you don't have it, then:

```bash
brew install python@3.11 ffmpeg git
```

## 2. Get the code (once)

```bash
cd ~
git clone https://github.com/hedobriggs/Whisper-Transcriber-Pro-XL.git
cd Whisper-Transcriber-Pro-XL
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Skip `requirements-diarization.txt` on an 8 GB laptop at first: it adds PyTorch (about 1 GB) and
speaker labelling is slow on a CPU. Add it later if you want to show speaker labels.

## 3. Start the app (every time)

```bash
cd ~/Whisper-Transcriber-Pro-XL
source .venv/bin/activate
export APP_PASSWORD='choose-a-long-password'
export SECRET_KEY='any-long-random-text-keep-it-the-same'
export WHISPER_COMPUTE_TYPE=int8     # faster on a laptop CPU
python app.py
```

Open http://127.0.0.1:5000 and sign in as `admin` with your `APP_PASSWORD`.
Stop it with `Ctrl+C`.

## 4. First transcription

- Pick **Base** (or **Small** for better accuracy). Avoid `large-v3` on this laptop: it works but is very slow without a GPU.
- The first run of each model downloads it (base is about 150 MB), so stay online.
- Use a short clip first (1–3 minutes) to check everything works.
- Use your own recording or one you have permission to use. Don't upload real participant audio for a demo.

## 5. Screenshots for the README, LinkedIn and Medium

Take them with `Shift+Cmd+4` (drag an area) or `Shift+Cmd+4` then `Space` (one window).
Save them into `docs/screenshots/` with these names to replace the sample ones.

| # | Screen | Why it matters | File name |
| - | ------ | -------------- | --------- |
| 1 | Terminal showing `python app.py` starting | Proves it runs on your own machine | `terminal-start.png` |
| 2 | Upload screen with a file chosen, project name and model filled in | Shows the workflow | `upload.png` |
| 3 | Recent transcripts list showing a job running, then done | Shows background jobs | `jobs.png` |
| 4 | Review editor with a real transcript, a flagged passage visible | The key screen | `review-editor.png` |
| 5 | Export menu open, and the Word export opened in Word/Pages | Real output people can use | `export-word.png` |
| 6 | **History** panel (audit log) after an edit and sign-off | Shows accountability | `audit-log.png` |
| 7 | GitHub Actions page with green ticks | Shows tests and CI pass | `ci-green.png` |
| 8 | Optional: Activity Monitor during a transcription | Shows it runs locally on CPU | `activity-monitor.png` |

Tips: hide bookmarks and other tabs, zoom the browser to 110–125% so text is readable on a phone,
and don't show passwords or personal files.

A 30–60 second screen recording (`Shift+Cmd+5`) of upload → review → export works well on LinkedIn.
