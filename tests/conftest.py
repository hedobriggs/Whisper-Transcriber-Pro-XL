import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fake_segment(start, end, text, probs=None, no_speech=0.01, logprob=-0.2):
    words = []
    toks = text.split()
    step = (end - start) / max(len(toks), 1)
    for i, tok in enumerate(toks):
        p = probs[i] if probs else 0.95
        words.append(SimpleNamespace(start=start + i * step, end=start + (i + 1) * step,
                                     word=" " + tok, probability=p))
    return SimpleNamespace(start=start, end=end, text=" " + text, words=words,
                           avg_logprob=logprob, no_speech_prob=no_speech)


class FakeModel:
    """Stands in for faster_whisper.WhisperModel so tests need no model download."""

    def __init__(self, segments):
        self.segments = segments
        self.kwargs = None

    def transcribe(self, path, **kwargs):
        self.kwargs = kwargs
        info = SimpleNamespace(language="en", language_probability=0.99,
                               duration=self.segments[-1].end if self.segments else 0.0)
        return iter(self.segments), info


@pytest.fixture
def fake_model(monkeypatch):
    import engine

    def install(segments):
        model = FakeModel(segments)
        monkeypatch.setattr(engine, "get_model", lambda profile: model)
        return model

    return install
