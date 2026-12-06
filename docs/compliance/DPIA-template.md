# Data protection impact assessment (DPIA): local transcription

A starting template for agencies and research teams using Whisper Transcriber Pro XL. Fill in the bracketed parts and have your data protection officer review it. This is not legal advice.

## 1. What the processing is

- **Purpose:** transcribing recorded research sessions (focus groups, depth interviews, taste tests) for analysis.
- **Data:** audio or video recordings, which may include voices, names and other details participants say aloud. Special category data may come up in some studies: [list any].
- **People affected:** research participants, moderators and interviewers.
- **Lawful basis:** [for example, consent recorded at recruitment, or legitimate interests].

## 2. Where the data goes

- Recordings are uploaded to the transcriber running on **[the agency's own laptop or server, named here]**.
- Transcription (Whisper via faster-whisper) and speaker labelling (pyannote) run **on that machine**. The software makes no calls to cloud transcription services, and there are **no third-party sub-processors** for transcription.
- Models are downloaded once at installation. After that the machine can be fully offline.
- Recordings, transcripts and the audit log are stored in the app's data folder: [path]. Access needs a named user account.

## 3. Safeguards built into the tool

| Risk | Safeguard |
| --- | --- |
| Recording sent to an outside service | All processing is local; no transcription data leaves the machine |
| Wrong words or invented text in the AI draft | Flags for low-confidence words and known Whisper artefacts; audio-synced review editor; "AI DRAFT – UNVERIFIED" mark on exports until a person signs off |
| Unclear who changed what | Named user accounts; append-only audit log of uploads, edits (before and after text), sign-offs and exports |
| Altered files | SHA-256 hash of each recording and each transcript version |
| Unauthorised access | Password-protected named accounts; the Docker setup only listens on this machine (localhost) |

## 4. Remaining risks and actions

- [ ] Encrypt the disk or volume holding the data folder: [method]
- [ ] Set how long recordings and transcripts are kept: [period], and who deletes them
- [ ] Decide who can have accounts and review that list every [period]
- [ ] Tell clients AI transcription is used: attach the tool's AI disclosure sheet to each delivery

## 5. Sign-off

| Role | Name | Date |
| --- | --- | --- |
| Project owner | | |
| Data protection officer | | |
