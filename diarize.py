"""
Speaker diarization with pyannote (speaker-diarization-community-1).

pyannote is optional: install requirements-diarization.txt to enable it.
The model runs fully offline once downloaded. Set DIARIZATION_MODEL to a
local folder for air-gapped machines, or HF_TOKEN to download it once
from Hugging Face (the model's licence must be accepted there first).
"""

import os
import threading
from typing import Dict, List, Optional, Tuple

from engine import Segment, Transcript

DIARIZATION_MODEL = os.environ.get(
    "DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")

# Turn = (start, end, speaker_id)
Turn = Tuple[float, float, str]

ROLE_TEMPLATES = {
    # first voice heard is usually the moderator
    "focus_group": lambda i: "Moderator" if i == 0 else f"R{i}",
    "interview": lambda i: "Interviewer" if i == 0 else ("Participant" if i == 1 else f"Speaker {i + 1}"),
    "generic": lambda i: f"Speaker {i + 1}",
}

_pipeline = None
_lock = threading.Lock()


def available() -> bool:
    try:
        import pyannote.audio  # noqa: F401
        return True
    except ImportError:
        return False


def _get_pipeline():
    global _pipeline
    with _lock:
        if _pipeline is None:
            from pyannote.audio import Pipeline
            print(f"Loading diarization model: {DIARIZATION_MODEL} ...")
            _pipeline = Pipeline.from_pretrained(
                DIARIZATION_MODEL, token=os.environ.get("HF_TOKEN") or None)
            try:
                import torch
                if torch.cuda.is_available():
                    _pipeline.to(torch.device("cuda"))
            except ImportError:
                pass
        return _pipeline


def run_pipeline(audio_path: str, num_speakers: Optional[int] = None,
                 min_speakers: Optional[int] = None,
                 max_speakers: Optional[int] = None) -> List[Turn]:
    """Return speaker turns, using the non-overlapping output meant for transcripts."""
    kwargs = {k: v for k, v in dict(num_speakers=num_speakers, min_speakers=min_speakers,
                                     max_speakers=max_speakers).items() if v}
    output = _get_pipeline()(audio_path, **kwargs)
    annotation = getattr(output, "exclusive_speaker_diarization", output)
    return [(t.start, t.end, str(label))
            for t, _, label in annotation.itertracks(yield_label=True)]


def _speaker_at(start: float, end: float, turns: List[Turn]) -> Optional[str]:
    """Speaker with the most overlap with [start, end]; nearest turn if none overlaps."""
    best, best_overlap = None, 0.0
    for t_start, t_end, spk in turns:
        overlap = min(end, t_end) - max(start, t_start)
        if overlap > best_overlap:
            best, best_overlap = spk, overlap
    if best is None and turns:
        mid = (start + end) / 2
        best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
    return best


def assign_speakers(transcript: Transcript, turns: List[Turn],
                    template: str = "generic") -> Transcript:
    """Label each word with a speaker and split segments where the speaker changes."""
    new_segments: List[Segment] = []
    for seg in transcript.segments:
        if not seg.words:
            seg.speaker = _speaker_at(seg.start, seg.end, turns)
            new_segments.append(seg)
            continue
        groups = []  # (speaker, [words])
        for w in seg.words:
            spk = _speaker_at(w.start, w.end, turns)
            if groups and groups[-1][0] == spk:
                groups[-1][1].append(w)
            else:
                groups.append((spk, [w]))
        for spk, words in groups:
            new_segments.append(Segment(
                id=0, start=words[0].start, end=words[-1].end,
                text="".join(w.text for w in words).strip(), words=words,
                avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
                flags=list(seg.flags), speaker=spk))
    for i, seg in enumerate(new_segments):
        seg.id = i
    transcript.segments = new_segments
    transcript.speaker_names = name_speakers(new_segments, template)
    return transcript


def name_speakers(segments: List[Segment], template: str = "generic") -> Dict[str, str]:
    """Map raw speaker ids to role labels in order of first appearance."""
    namer = ROLE_TEMPLATES.get(template, ROLE_TEMPLATES["generic"])
    names: Dict[str, str] = {}
    for seg in segments:
        if seg.speaker is not None and seg.speaker not in names:
            names[seg.speaker] = namer(len(names))
    return names


def diarize(audio_path: str, transcript: Transcript, template: str = "generic",
            num_speakers: Optional[int] = None) -> Transcript:
    turns = run_pipeline(audio_path, num_speakers=num_speakers)
    return assign_speakers(transcript, turns, template)


def format_by_speaker(transcript: Transcript) -> str:
    """Plain-text transcript with one block per speaker turn and a timestamp."""
    names = transcript.speaker_names or {}
    blocks, current, text = [], None, []
    for seg in transcript.segments:
        if seg.speaker != current and text:
            blocks.append(text)
            text = []
        if not text:
            stamp = _hms(seg.start)
            label = names.get(seg.speaker, seg.speaker or "Unknown")
            text = [f"[{stamp}] {label}:", seg.text]
        else:
            text.append(seg.text)
        current = seg.speaker
    if text:
        blocks.append(text)
    return "\n\n".join(" ".join(b) for b in blocks)


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
