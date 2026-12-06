import diarize
import engine
from conftest import fake_segment


def _transcript(fake_model, segments):
    fake_model(segments)
    return engine.transcribe("x.wav")


def test_splits_segment_when_speaker_changes(fake_model):
    # one Whisper segment covering two voices
    t = _transcript(fake_model, [fake_segment(0.0, 4.0, "how was it really salty")])
    turns = [(0.0, 2.4, "SPEAKER_00"), (2.4, 4.0, "SPEAKER_01")]
    diarize.assign_speakers(t, turns, template="focus_group")
    assert [s.speaker for s in t.segments] == ["SPEAKER_00", "SPEAKER_01"]
    assert [s.text for s in t.segments] == ["how was it", "really salty"]
    assert [s.id for s in t.segments] == [0, 1]
    assert t.speaker_names == {"SPEAKER_00": "Moderator", "SPEAKER_01": "R1"}


def test_word_outside_any_turn_goes_to_nearest(fake_model):
    t = _transcript(fake_model, [fake_segment(10.0, 11.0, "yes")])
    diarize.assign_speakers(t, [(0.0, 2.0, "A"), (11.5, 13.0, "B")])
    assert t.segments[0].speaker == "B"


def test_role_templates_follow_first_appearance(fake_model):
    t = _transcript(fake_model, [fake_segment(0, 1, "hi"), fake_segment(1, 2, "hello"),
                                 fake_segment(2, 3, "hey")])
    diarize.assign_speakers(t, [(0, 1, "S2"), (1, 2, "S0"), (2, 3, "S1")], template="interview")
    assert t.speaker_names == {"S2": "Interviewer", "S0": "Participant", "S1": "Speaker 3"}


def test_format_by_speaker(fake_model):
    t = _transcript(fake_model, [fake_segment(0, 1, "Welcome."), fake_segment(1, 2, "Thanks."),
                                 fake_segment(65, 66, "Great.")])
    diarize.assign_speakers(t, [(0, 1, "A"), (1, 2, "B"), (60, 70, "B")], template="focus_group")
    assert diarize.format_by_speaker(t) == (
        "[00:00:00] Moderator: Welcome.\n\n[00:00:01] R1: Thanks.\n\n[00:01:05] Great.")
