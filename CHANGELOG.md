# Changelog

## [1.0.0] — Research Edition (unreleased)

### Security
- Removed the hard-coded shared password; first-run admin password comes from `APP_PASSWORD` (or is generated and printed).
- Upload size limit, allow-listed model names, HTTP-only session cookies, non-root Docker user, services bound to localhost.

### Added
- faster-whisper engine with `large-v3` and `large-v3-turbo` profiles, word timestamps and confidence.
- Flags for low-confidence words, likely silence and common Whisper artefacts.
- Speaker labels with pyannote and focus-group / interview role templates.
- Background job queue with projects, saved in SQLite; interrupted jobs resume on restart.
- Audio-synced review editor: play from a timestamp, edit text, rename or merge speakers, sign off.
- Exports: Word, TXT, SRT, VTT, CSV, MAXQDA and an AI disclosure sheet.
- Named user accounts, SHA-256 hashes of media and transcripts, append-only audit log.
- DPIA template.
- GitHub Actions CI (tests on Python 3.11 and 3.13, Docker build), MIT licence, README with architecture and screenshots, Mac run guide.

### Changed
- New look across every page: soft warm-grey background, black pill buttons, frosted cards and the Outfit typeface (bundled, so the app still works offline). Shared styles live in `static/theme.css`.

### Fixed
- Readable transcript layout: Whisper's short segments are joined into proper paragraphs that break on speaker turns, pauses and length (only at sentence ends where possible), with a timestamp per paragraph and the speaker name at the start of each turn. Stray spaces before punctuation, leading "..." and lowercase sentence starts at segment joins are tidied. The result view, TXT, Word and MAXQDA exports all use the same layout.
- Python 3.13 support (`audioop-lts` replaces the removed `audioop` module used by pydub).

## [0.2.0] — 2026-08-31
- Login screen and redesigned UI.

## [0.1.0] — 2026-08-26
- First version: Flask app with openai-whisper (tiny/base/small), noise reduction, .txt export, Docker with Prometheus and Grafana.
