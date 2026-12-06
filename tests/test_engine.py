import engine
from conftest import fake_segment


def test_transcribe_keeps_timestamps_and_words(fake_model):
    model = fake_model([fake_segment(0.0, 2.0, "Hello everyone"),
                        fake_segment(5.0, 7.0, "Welcome to the group")])
    t = engine.transcribe("x.wav", profile="base")
    assert t.language == "en"
    assert [s.start for s in t.segments] == [0.0, 5.0]
    assert t.segments[1].words[0].text == " Welcome"
    # hallucination guards are on
    assert model.kwargs["vad_filter"] is True
    assert model.kwargs["temperature"] == 0.0
    assert model.kwargs["condition_on_previous_text"] is False
    assert model.kwargs["word_timestamps"] is True


def test_flags_stock_phrases_repeats_and_low_confidence(fake_model):
    fake_model([
        fake_segment(0, 2, "We tried the new seasoning"),
        fake_segment(2, 4, "Thanks for watching!"),
        fake_segment(4, 6, "Thanks for watching!"),
        fake_segment(6, 8, "It tasted salty", probs=[0.9, 0.2, 0.9]),
    ])
    t = engine.transcribe("x.wav")
    assert t.segments[0].flags == []
    assert "stock_phrase" in t.segments[1].flags
    assert "repeated" in t.segments[2].flags
    assert t.segments[3].flags == ["low_confidence"]


def test_paragraphs_break_on_long_pauses():
    segs = [{"start": 0, "end": 1, "text": "One."},
            {"start": 1.5, "end": 2, "text": "Two."},
            {"start": 5, "end": 6, "text": "Three."}]
    assert engine.format_with_paragraphs(segs) == "[00:00:00] One. Two.\n\n[00:00:05] Three."


def test_unknown_profile_rejected():
    import pytest
    with pytest.raises(ValueError):
        engine.get_model("huge")
