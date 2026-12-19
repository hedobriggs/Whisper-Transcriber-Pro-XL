"""
Turn Whisper segments into readable paragraphs.

Whisper cuts audio into short segments (often 2-6 seconds) that rarely line
up with sentences. Joined naively they give either one wall of text or a
choppy list of half-sentences. This module:

- tidies the text of each segment (spacing, punctuation, stray artefacts),
- groups segments into paragraphs that start a new block when the speaker
  changes, after a long pause, or when a paragraph gets too long, and only
  breaks at the end of a sentence where it can,
- renders the paragraphs as plain text with a timestamp on each one and the
  speaker name at the start of each turn.

Everything here works on the transcript dict (as stored) or on Segment
objects, so the UI, the review editor and the exports all share one layout.
"""

import re
from typing import Dict, List, Optional

PAUSE_SECONDS = 1.0      # a gap this long after a full sentence starts a new paragraph
LONG_PAUSE_SECONDS = 4.0  # a gap this long starts a new paragraph even mid-sentence
SOFT_MAX_WORDS = 80      # past this, break at the next sentence end
HARD_MAX_WORDS = 160     # past this, break at the next segment whatever happens

# a full stop, ! or ? (optionally inside quotes/brackets). A trailing "..." means
# the speaker trailed off mid-sentence, so it does not count.
_SENTENCE_END = re.compile(r"(?:(?<!\.)\.|[!?])[\"'”’)\]]*$")


def _get(seg, key, default=None):
    if isinstance(seg, dict):
        return seg.get(key, default)
    return getattr(seg, key, default)


def clean_text(text: str, language: Optional[str] = None) -> str:
    """Tidy one segment's text without changing the words."""
    if not text:
        return ""
    t = " ".join(text.split())
    # Whisper sometimes prefixes continuations with "..." or "- "
    t = re.sub(r"^(?:\.{2,}|…|-+)\s*", "", t)
    # no space before punctuation: "word ," -> "word,"
    t = re.sub(r"\s+([,.;:!?…])", r"\1", t)
    # collapse runs like ",," or ". ." (but keep a real ellipsis "...")
    t = re.sub(r"([,;:!?])\1+", r"\1", t)
    t = re.sub(r"\.\s+\.(?!\.)", ".", t)
    # missing space after a sentence end: "done.Next" -> "done. Next"
    t = re.sub(r"([.!?])([A-Z][a-z])", r"\1 \2", t)
    if language == "en":
        # the pronoun "i" on its own: "i mean", "i'd"
        t = re.sub(r"\bi\b(?=['’]|\s|$)", "I", t)
    return t.strip()


def _join(parts: List[str]) -> str:
    """Join cleaned segment texts and capitalise sentence starts."""
    out = ""
    for part in parts:
        if not part:
            continue
        if not out:
            part = part.lstrip(",;: ")
            out = part[:1].upper() + part[1:]
            continue
        if part[0] in ",;:":
            # segment began with the previous sentence's punctuation: ", quite smoky"
            out += part[0]
            part = part[1:].lstrip()
            if not part:
                continue
        if _SENTENCE_END.search(out):
            part = part[:1].upper() + part[1:]
        out += " " + part
    return out


def _ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search(text.strip()))


def speaker_label(names: Dict[str, str], speaker: Optional[str]) -> str:
    """Display name, or "" when speaker labels are off (no names at all)."""
    if not names:
        return ""
    return names.get(speaker, speaker or "Unknown")


def paragraphs(segments, speaker_names: Optional[Dict[str, str]] = None,
               language: Optional[str] = None) -> List[Dict]:
    """
    Group segments into paragraphs.

    Returns a list of {"start", "end", "speaker", "new_turn", "text", "segment_ids"}.
    "speaker" is the display name ("" when speakers are off). "new_turn" is True
    for the first paragraph of each speaker turn.
    """
    names = speaker_names or {}
    out: List[Dict] = []
    current = None
    words = 0

    for seg in segments:
        text = clean_text(_get(seg, "text", ""), language)
        if not text:
            continue
        spk = speaker_label(names, _get(seg, "speaker"))
        start, end = _get(seg, "start", 0.0), _get(seg, "end", 0.0)

        if current is not None:
            gap = start - current["end"]
            last = current["parts"][-1]
            new_speaker = spk != current["speaker"]
            sentence_done = _ends_sentence(last)
            new_para = (
                new_speaker
                or gap >= LONG_PAUSE_SECONDS
                or (sentence_done and gap >= PAUSE_SECONDS)
                or (sentence_done and words >= SOFT_MAX_WORDS)
                or words >= HARD_MAX_WORDS
            )
            if not new_para:
                current["parts"].append(text)
                current["end"] = end
                current["segment_ids"].append(_get(seg, "id"))
                words += len(text.split())
                continue
            out.append(current)

        current = {"start": start, "end": end, "speaker": spk,
                   "new_turn": not out or out[-1]["speaker"] != spk,
                   "parts": [text], "segment_ids": [_get(seg, "id")]}
        words = len(text.split())

    if current is not None:
        out.append(current)
    for p in out:
        p["text"] = _join(p.pop("parts"))
    return out


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_text(paras: List[Dict], timestamps: bool = True) -> str:
    """Plain text: one paragraph per block, speaker name at the start of each turn."""
    blocks = []
    for p in paras:
        prefix = f"[{hms(p['start'])}] " if timestamps else ""
        label = f"{p['speaker']}: " if p["speaker"] and p["new_turn"] else ""
        blocks.append(f"{prefix}{label}{p['text']}")
    return "\n\n".join(blocks)


def transcript_text(transcript) -> str:
    """The readable text shown in the app and saved with the job."""
    return render_text(paragraphs(_get(transcript, "segments", []),
                                  _get(transcript, "speaker_names", {}) or {},
                                  _get(transcript, "language")))
