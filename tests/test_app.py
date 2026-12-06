import io
import os

import pytest

os.environ["APP_PASSWORD"] = "test-pass"

from conftest import fake_segment  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_module
    import jobs
    import store
    monkeypatch.setattr(store, "DATA_DIR", str(tmp_path))
    # run jobs inline so tests don't race the worker thread
    monkeypatch.setattr(jobs, "submit", jobs.process)
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def login(client):
    return client.post("/login", data={"password": "test-pass"})


def upload(client, **form):
    data = {"model": "base", "enhance": "false", "file": (io.BytesIO(b"x"), "group1.mp3")}
    data.update(form)
    return client.post("/api/jobs", data=data)


def test_login_required(client):
    assert client.get("/").status_code == 302
    assert client.get("/api/jobs").status_code == 401
    assert "Incorrect" in client.post("/login", data={"password": "nope"}).text
    assert login(client).status_code == 302
    assert client.get("/").status_code == 200


def test_unknown_model_rejected(client):
    login(client)
    assert upload(client, model="huge").status_code == 400


def test_job_runs_and_is_saved(client, fake_model):
    fake_model([fake_segment(0, 1, "Hello"), fake_segment(4, 5, "Thanks for watching")])
    login(client)
    r = upload(client, project="Taste test")
    assert r.status_code == 202
    job_id = r.get_json()["id"]

    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["status"] == "done", job
    assert job["progress"] == 1.0
    assert job["text"] == "Hello\n\nThanks for watching"
    assert job["flagged"] == 1
    assert job["project"] == "Taste test"
    assert "media_path" not in job
    assert job["transcript"]["segments"][0]["words"][0]["start"] == 0

    listed = client.get("/api/jobs").get_json()
    assert [j["id"] for j in listed] == [job_id]
    assert client.get("/api/projects").get_json()[0]["name"] == "Taste test"
    assert client.get(f"/media/{job_id}").data == b"x"


def test_failed_job_reports_error(client, monkeypatch):
    import engine

    def boom(*a, **k):
        raise RuntimeError("decoder exploded")
    monkeypatch.setattr(engine, "transcribe", boom)
    login(client)
    job_id = upload(client).get_json()["id"]
    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["status"] == "failed"
    assert "decoder exploded" in job["error"]


def test_interrupted_jobs_are_requeued(client):
    import store
    pid = store.get_or_create_project("P")
    jid = store.create_job(pid, "a.mp3", "/nowhere", {})
    store.update_job(jid, status="running", progress=0.5)
    assert store.requeue_interrupted() == [jid]
    assert store.get_job(jid)["status"] == "queued"


def test_speakers_need_pyannote(client, monkeypatch):
    import diarize
    monkeypatch.setattr(diarize, "available", lambda: False)
    login(client)
    r = upload(client, speakers="focus_group")
    assert r.status_code == 400
    assert "pyannote" in r.get_json()["error"]


def test_job_with_speakers(client, fake_model, monkeypatch):
    import audio
    import diarize
    fake_model([fake_segment(0, 1, "Welcome"), fake_segment(1, 2, "Hi")])
    monkeypatch.setattr(diarize, "available", lambda: True)
    monkeypatch.setattr(diarize, "run_pipeline",
                        lambda path, num_speakers=None: [(0, 1, "A"), (1, 2, "B")])
    monkeypatch.setattr(audio, "to_wav", lambda p: open(p + ".wav", "w").close() or p + ".wav")
    login(client)
    job_id = upload(client, speakers="focus_group", num_speakers="2").get_json()["id"]
    job = client.get(f"/api/jobs/{job_id}").get_json()
    assert job["status"] == "done", job
    assert job["text"] == "[00:00:00] Moderator: Welcome\n\n[00:00:01] R1: Hi"
    assert job["transcript"]["speaker_names"] == {"A": "Moderator", "B": "R1"}


def test_export_endpoint(client, fake_model):
    fake_model([fake_segment(0, 1, "Hello")])
    login(client)
    job_id = upload(client).get_json()["id"]
    r = client.get(f"/api/jobs/{job_id}/export/srt")
    assert r.status_code == 200
    assert 'filename="group1.srt"' in r.headers["Content-Disposition"]
    assert b"00:00:00,000 --> 00:00:01,000" in r.data
    assert client.get(f"/api/jobs/{job_id}/export/docx").data[:2] == b"PK"
    assert client.get(f"/api/jobs/{job_id}/export/exe").status_code == 400
