import pytest

import diarize
import engine
import review
from conftest import fake_segment
from test_app import client, login, upload  # noqa: F401


def _draft(fake_model, speakers=True):
    fake_model([fake_segment(0, 1, "Welcome all", probs=[0.9, 0.3]),
                fake_segment(1, 2, "It was salty"),
                fake_segment(2, 3, "Too salty")])
    t = engine.transcribe("x.wav")
    if speakers:
        diarize.assign_speakers(t, [(0, 1, "A"), (1, 2, "B"), (2, 3, "C")], template="focus_group")
    return t.to_dict()


def test_text_edit_marks_segment_and_clears_word_flags(fake_model):
    draft = _draft(fake_model)
    new, text = review.apply_edits(draft, {"segments": [{"id": 0, "text": "Welcome, all"}]})
    seg = new["segments"][0]
    assert seg["text"] == "Welcome, all" and seg["edited"] and seg["words"] == []
    assert "low_confidence" not in seg["flags"]
    assert not new["segments"][1]["edited"]
    assert text.startswith("[00:00:00] Moderator: Welcome, all")
    # the draft passed in is untouched
    assert draft["segments"][0]["text"] == "Welcome all"


def test_rename_and_merge_speakers(fake_model):
    draft = _draft(fake_model)
    new, text = review.apply_edits(draft, {
        "speaker_names": {"A": "Jo (moderator)", "B": "R1", "C": "R2"},
        "segments": [{"id": 2, "speaker": "B"}],
    })
    assert new["speaker_names"] == {"A": "Jo (moderator)", "B": "R1"}
    assert text == "[00:00:00] Jo (moderator): Welcome all\n\n[00:00:01] R1: It was salty Too salty"


@pytest.mark.parametrize("payload", [
    {"segments": [{"id": 99, "text": "x"}]},
    {"segments": [{"id": 0, "speaker": "nobody"}]},
    {"speaker_names": {"A": ""}},
    {"speaker_names": {"bad id!": "X"}},
    {"segments": [{"id": 0, "text": "x" * 6000}]},
])
def test_bad_edits_rejected(fake_model, payload):
    with pytest.raises(review.EditError):
        review.apply_edits(_draft(fake_model), payload)


def test_save_keeps_ai_draft(client, fake_model):  # noqa: F811
    fake_model([fake_segment(0, 1, "Helo"), fake_segment(5, 6, "world")])
    login(client)
    job_id = upload(client).get_json()["id"]
    assert client.get(f"/review/{job_id}").status_code == 200

    r = client.put(f"/api/jobs/{job_id}/transcript", json={"segments": [{"id": 0, "text": "Hello"}]})
    assert r.status_code == 200, r.get_json()

    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["has_edits"]
    assert job["text"] == "[00:00:00] Hello\n\n[00:00:05] World"
    assert job["transcript"]["segments"][0]["text"] == "Hello"
    assert job["draft"]["segments"][0]["text"] == "Helo"

    bad = client.put(f"/api/jobs/{job_id}/transcript", json={"segments": [{"id": 7, "text": "x"}]})
    assert bad.status_code == 400
