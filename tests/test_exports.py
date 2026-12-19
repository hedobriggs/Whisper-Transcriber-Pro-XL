import io

import pytest

import exports

T = {
    "language": "en", "language_probability": 0.99, "duration": 3725.4, "model": "large-v3",
    "speaker_names": {"A": "Moderator", "B": "R1"},
    "segments": [
        {"id": 0, "start": 0.0, "end": 2.5, "text": "Welcome, everyone.", "speaker": "A",
         "flags": [], "edited": False, "words": []},
        {"id": 1, "start": 2.5, "end": 4.25, "text": "It was salty.", "speaker": "B",
         "flags": ["low_confidence"], "edited": True, "words": []},
        {"id": 2, "start": 3723.05, "end": 3725.4, "text": "Too salty, \"really\".", "speaker": "B",
         "flags": [], "edited": False, "words": []},
    ],
}
META = {"filename": "group1.mp4", "project": "Seasoning test", "reviewed": False}


def test_srt():
    out = exports.to_srt(T, META).decode()
    assert out.startswith("1\n00:00:00,000 --> 00:00:02,500\nModerator: Welcome, everyone.\n")
    assert "3\n01:02:03,050 --> 01:02:05,400\nR1: Too salty" in out


def test_vtt_uses_voice_tags():
    out = exports.to_vtt(T, META).decode()
    assert out.startswith("WEBVTT\n")
    assert "00:00:02.500 --> 00:00:04.250\n<v R1>It was salty." in out


def test_csv_round_trips():
    import csv
    rows = list(csv.reader(io.StringIO(exports.to_csv(T, META).decode("utf-8-sig"))))
    assert rows[0][:3] == ["segment", "start", "end"]
    assert rows[2][5:] == ["R1", "It was salty.", "low_confidence", "yes"]
    assert rows[3][6] == 'Too salty, "really".'


def test_txt_paragraphs():
    assert exports.to_txt(T, META).decode().startswith("AI DRAFT")
    out = exports.to_txt(T, {**META, "reviewed": True}).decode()
    # the hour-long gap starts a new paragraph; the speaker name only opens a turn
    assert out == ("[00:00:00] Moderator: Welcome, everyone.\n\n"
                   "[00:00:02] R1: It was salty.\n\n"
                   "[01:02:03] Too salty, \"really\".\n")


def test_maxqda_timestamps():
    out = exports.to_maxqda(T, META).decode()
    assert "Moderator: Welcome, everyone. #00:00:00-0#" in out
    assert "#00:00:02-5#" in out


@pytest.mark.parametrize("reviewed,banner", [(False, "AI DRAFT"), (True, "Reviewed transcript")])
def test_docx(reviewed, banner):
    from docx import Document
    data = exports.to_docx(T, {**META, "reviewed": reviewed})
    doc = Document(io.BytesIO(data))
    assert banner in doc.sections[0].header.paragraphs[0].text
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "[00:00:00] Moderator: Welcome, everyone." in text
    assert "Speakers: Moderator, R1" in text
    cells = {r.cells[0].text: r.cells[1].text for r in doc.tables[0].rows}
    assert cells["Recording"] == "group1.mp4" and cells["Duration"] == "01:02:05"


def test_plain_transcript_without_speakers():
    t = {**T, "speaker_names": {}, "segments": [{**s, "speaker": None} for s in T["segments"]]}
    assert exports.to_srt(t, META).decode().split("\n")[2] == "Welcome, everyone."
