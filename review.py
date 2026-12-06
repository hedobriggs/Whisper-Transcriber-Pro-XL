"""Apply a reviewer's edits to a transcript."""

import re
from typing import Tuple

import diarize
import engine

MAX_SEGMENT_CHARS = 5000
MAX_NAME_CHARS = 60
SPEAKER_ID = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")


class EditError(ValueError):
    pass


def apply_edits(current: dict, payload: dict) -> Tuple[dict, str]:
    """
    current: transcript dict (latest version).
    payload: {"speaker_names": {id: name}, "segments": [{"id", "text", "speaker"}]}
    Returns the new transcript dict and its plain text.
    Timings come from the server copy; only text, speaker and names change.
    """
    transcript = engine.transcript_from_dict(current)

    names = payload.get("speaker_names", transcript.speaker_names) or {}
    if not isinstance(names, dict):
        raise EditError("speaker_names must be an object")
    clean_names = {}
    for spk, name in names.items():
        if not SPEAKER_ID.match(str(spk)) or not isinstance(name, str):
            raise EditError(f"Bad speaker: {spk!r}")
        name = name.strip()[:MAX_NAME_CHARS]
        if not name:
            raise EditError("Speaker names cannot be empty")
        clean_names[spk] = name

    by_id = {seg.id: seg for seg in transcript.segments}
    for edit in payload.get("segments", []):
        seg = by_id.get(edit.get("id"))
        if seg is None:
            raise EditError(f"Unknown segment: {edit.get('id')!r}")
        if "text" in edit:
            text = edit["text"]
            if not isinstance(text, str) or len(text) > MAX_SEGMENT_CHARS:
                raise EditError(f"Bad text for segment {seg.id}")
            text = " ".join(text.split())
            if text != seg.text:
                seg.text = text
                seg.edited = True
                seg.words = []  # word timings no longer match the text
                seg.flags = []  # a person has now checked and rewritten this passage
        if "speaker" in edit:
            spk = edit["speaker"]
            if spk is not None and spk not in clean_names:
                raise EditError(f"Unknown speaker for segment {seg.id}")
            seg.speaker = spk

    # drop names no segment uses any more (e.g. after merging two speakers)
    used = {seg.speaker for seg in transcript.segments}
    transcript.speaker_names = {k: v for k, v in clean_names.items() if k in used}

    if transcript.speaker_names:
        text = diarize.format_by_speaker(transcript)
    else:
        text = engine.format_with_paragraphs(transcript.segments)
    return transcript.to_dict(), text


def diff(before: dict, after: dict) -> dict:
    """Summary of what a reviewer changed, kept in the audit log."""
    b = {s["id"]: s for s in before["segments"]}
    text_changes, speaker_changes = [], 0
    for seg in after["segments"]:
        old = b.get(seg["id"])
        if not old:
            continue
        if old["text"] != seg["text"]:
            text_changes.append({"id": seg["id"], "start": seg["start"],
                                 "before": old["text"], "after": seg["text"]})
        if old.get("speaker") != seg.get("speaker"):
            speaker_changes += 1
    renamed = {k: {"before": v, "after": after.get("speaker_names", {}).get(k)}
               for k, v in (before.get("speaker_names") or {}).items()
               if after.get("speaker_names", {}).get(k) != v}
    return {"text_changes": text_changes, "speaker_changes": speaker_changes,
            "speakers_renamed_or_merged": renamed}
