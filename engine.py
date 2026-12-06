"""
Speech engine: Whisper via faster-whisper (CTranslate2).

Returns timestamped segments with word-level timings and confidence, and
flags segments that look like known Whisper hallucinations so a reviewer
can check them against the audio.
"""

import os
import re
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# name shown in the UI -> faster-whisper model id
MODEL_PROFILES = {
    "tiny": "tiny",
    "base": "base",
    "small": "small",
    "large-v3-turbo": "large-v3-turbo",  # fast, but not trained to translate
    "large-v3": "large-v3",              # most accurate, best on accents
}

DEVICE = os.environ.get("WHISPER_DEVICE", "auto")          # "cpu", "cuda" or "auto"
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "default")  # e.g. "int8"

# Phrases Whisper is known to invent over silence or music.
STOCK_ARTEFACTS = [
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "see you in the next video",
]

LOW_CONFIDENCE = 0.5


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: List[Word] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    flags: List[str] = field(default_factory=list)
    speaker: Optional[str] = None
    edited: bool = False   # text changed by a human reviewer


@dataclass
class Transcript:
    language: str
    language_probability: float
    duration: float
    model: str
    segments: List[Segment]
    # raw speaker id -> display name, e.g. {"SPEAKER_00": "Moderator"}
    speaker_names: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


_models = {}
_models_lock = threading.Lock()


def get_model(profile: str):
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model: {profile}")
    with _models_lock:
        if profile not in _models:
            from faster_whisper import WhisperModel
            print(f"Loading Whisper model: {profile} ...")
            _models[profile] = WhisperModel(
                MODEL_PROFILES[profile], device=DEVICE, compute_type=COMPUTE_TYPE
            )
        return _models[profile]


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def flag_segments(segments: List[Segment]) -> None:
    """Add review flags to segments in place."""
    prev = None
    for seg in segments:
        norm = _normalise(seg.text)
        if any(a in norm for a in STOCK_ARTEFACTS):
            seg.flags.append("stock_phrase")
        if prev is not None and norm and norm == prev:
            seg.flags.append("repeated")
        words = norm.split()
        if len(words) >= 8 and len(set(words)) <= len(words) // 4:
            seg.flags.append("repetitive")
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            seg.flags.append("possible_silence")
        if seg.words and min(w.probability for w in seg.words) < LOW_CONFIDENCE:
            seg.flags.append("low_confidence")
        prev = norm


def transcript_from_dict(d: dict) -> Transcript:
    segments = [Segment(**{**s, "words": [Word(**w) for w in s.get("words", [])]})
                for s in d.get("segments", [])]
    return Transcript(**{**d, "segments": segments})


def transcribe(audio_path: str, profile: str = "base", language: Optional[str] = None,
               task: str = "transcribe", on_progress=None) -> Transcript:
    """Transcribe a file. task="translate" gives English output.

    on_progress, if given, is called with a fraction from 0 to 1.
    """
    model = get_model(profile)
    seg_iter, info = model.transcribe(
        audio_path,
        language=language,
        task=task,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    segments = []
    for i, s in enumerate(seg_iter):
        words = [Word(round(w.start, 3), round(w.end, 3), w.word, round(w.probability, 3))
                 for w in (s.words or [])]
        segments.append(Segment(
            id=i, start=round(s.start, 3), end=round(s.end, 3), text=s.text.strip(),
            words=words, avg_logprob=round(s.avg_logprob, 3),
            no_speech_prob=round(s.no_speech_prob, 3),
        ))
        if on_progress and info.duration:
            on_progress(min(s.end / info.duration, 1.0))
    flag_segments(segments)
    return Transcript(
        language=info.language,
        language_probability=round(info.language_probability, 3),
        duration=round(info.duration, 3),
        model=profile,
        segments=segments,
    )


def format_with_paragraphs(segments, pause_threshold: float = 2.0) -> str:
    """Join segments into paragraphs, breaking on pauses longer than the threshold."""
    if not segments:
        return ""
    get = (lambda s, k: s[k]) if isinstance(segments[0], dict) else getattr
    paragraphs, current = [], [get(segments[0], "text").strip()]
    for prev, seg in zip(segments, segments[1:]):
        if get(seg, "start") - get(prev, "end") > pause_threshold:
            paragraphs.append(" ".join(current))
            current = []
        current.append(get(seg, "text").strip())
    paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)
