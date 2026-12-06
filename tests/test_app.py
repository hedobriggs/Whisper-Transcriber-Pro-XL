import io
import os

import pytest

os.environ["APP_PASSWORD"] = "test-pass"

from conftest import fake_segment  # noqa: E402


@pytest.fixture
def client():
    import app as app_module
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def login(client):
    return client.post("/login", data={"password": "test-pass"})


def test_login_required(client):
    assert client.get("/").status_code == 302
    assert "Incorrect" in client.post("/login", data={"password": "nope"}).text
    assert login(client).status_code == 302
    assert client.get("/").status_code == 200


def test_unknown_model_rejected(client):
    login(client)
    r = client.post("/transcribe", data={"model": "huge",
                                         "file": (io.BytesIO(b"x"), "a.mp3")})
    assert r.status_code == 400


def test_transcribe_returns_segments(client, fake_model):
    fake_model([fake_segment(0, 1, "Hello"), fake_segment(4, 5, "Thanks for watching")])
    login(client)
    r = client.post("/transcribe", data={"model": "base", "enhance": "false",
                                         "file": (io.BytesIO(b"x"), "a.mp3")})
    data = r.get_json()
    assert r.status_code == 200, data
    assert data["text"] == "Hello\n\nThanks for watching"
    assert data["flagged"] == 1
    assert data["transcript"]["segments"][0]["words"][0]["start"] == 0


def test_speakers_need_pyannote(client, monkeypatch):
    import diarize
    monkeypatch.setattr(diarize, "available", lambda: False)
    login(client)
    r = client.post("/transcribe", data={"model": "base", "speakers": "focus_group",
                                         "file": (io.BytesIO(b"x"), "a.mp3")})
    assert r.status_code == 400
    assert "pyannote" in r.get_json()["error"]


def test_transcribe_with_speakers(client, fake_model, monkeypatch):
    import app as app_module
    import diarize
    fake_model([fake_segment(0, 1, "Welcome"), fake_segment(1, 2, "Hi")])
    monkeypatch.setattr(diarize, "available", lambda: True)
    monkeypatch.setattr(diarize, "run_pipeline",
                        lambda path, num_speakers=None: [(0, 1, "A"), (1, 2, "B")])
    monkeypatch.setattr(app_module, "to_wav", lambda p: open(p + ".wav", "w").close() or p + ".wav")
    login(client)
    r = client.post("/transcribe", data={"model": "base", "enhance": "false",
                                         "speakers": "focus_group", "num_speakers": "2",
                                         "file": (io.BytesIO(b"x"), "a.mp3")})
    data = r.get_json()
    assert r.status_code == 200, data
    assert data["text"] == "[00:00:00] Moderator: Welcome\n\n[00:00:01] R1: Hi"
    assert data["transcript"]["speaker_names"] == {"A": "Moderator", "B": "R1"}
