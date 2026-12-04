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
