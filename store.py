"""
Local storage: SQLite for projects and jobs, a folder for uploaded media.

Everything lives under DATA_DIR (default ./data). Nothing leaves the machine.
"""

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Optional

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    filename TEXT NOT NULL,
    media_path TEXT NOT NULL,
    options TEXT NOT NULL,
    status TEXT NOT NULL,          -- queued, running, done, failed
    progress REAL NOT NULL DEFAULT 0,
    error TEXT,
    text TEXT,
    transcript TEXT,               -- AI draft, never changed after the job finishes
    edited TEXT,                   -- latest human-reviewed version, if any
    edited_at REAL,
    created_at REAL NOT NULL,
    finished_at REAL
);
"""

_local = threading.local()


def media_dir() -> str:
    path = os.path.join(DATA_DIR, "media")
    os.makedirs(path, exist_ok=True)
    return path


def db() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None or getattr(_local, "dir", None) != DATA_DIR:
        os.makedirs(DATA_DIR, exist_ok=True)
        conn = sqlite3.connect(os.path.join(DATA_DIR, "transcriber.db"), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        _migrate(conn)
        _local.conn, _local.dir = conn, DATA_DIR
    return conn


def _migrate(conn):
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
    for col, typ in (("edited", "TEXT"), ("edited_at", "REAL")):
        if col not in cols:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typ}")


def get_or_create_project(name: str) -> str:
    name = (name or "").strip() or "Default"
    conn = db()
    row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
    if row:
        return row["id"]
    pid = uuid.uuid4().hex
    with conn:
        conn.execute("INSERT INTO projects VALUES (?, ?, ?)", (pid, name, time.time()))
    return pid


def list_projects():
    rows = db().execute("""
        SELECT p.id, p.name, p.created_at, COUNT(j.id) AS jobs
        FROM projects p LEFT JOIN jobs j ON j.project_id = p.id
        GROUP BY p.id ORDER BY p.created_at DESC""").fetchall()
    return [dict(r) for r in rows]


def create_job(project_id: str, filename: str, media_path: str, options: dict) -> str:
    jid = uuid.uuid4().hex
    with db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, project_id, filename, media_path, options, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, 'queued', ?)",
            (jid, project_id, filename, media_path, json.dumps(options), time.time()))
    return jid


def update_job(job_id: str, **fields):
    if "transcript" in fields and not isinstance(fields["transcript"], (str, type(None))):
        fields["transcript"] = json.dumps(fields["transcript"])
    if fields.get("status") in ("done", "failed"):
        fields["finished_at"] = time.time()
    cols = ", ".join(f"{k} = ?" for k in fields)
    with db() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))


def get_job(job_id: str, full: bool = True) -> Optional[dict]:
    row = db().execute("SELECT j.*, p.name AS project FROM jobs j JOIN projects p ON p.id = j.project_id"
                       " WHERE j.id = ?", (job_id,)).fetchone()
    if not row:
        return None
    job = dict(row)
    job["options"] = json.loads(job["options"])
    for key in ("transcript", "edited"):
        job[key] = json.loads(job[key]) if (full and job[key]) else None
    if not full:
        job.pop("text", None)
    return job


def save_edit(job_id: str, transcript: dict, text: str):
    with db() as conn:
        conn.execute("UPDATE jobs SET edited = ?, edited_at = ?, text = ? WHERE id = ?",
                     (json.dumps(transcript), time.time(), text, job_id))


def list_jobs(project_id: Optional[str] = None, limit: int = 100):
    sql = ("SELECT j.id, j.filename, j.status, j.progress, j.error, j.created_at, j.finished_at,"
           " p.name AS project FROM jobs j JOIN projects p ON p.id = j.project_id")
    args = ()
    if project_id:
        sql += " WHERE j.project_id = ?"
        args = (project_id,)
    sql += " ORDER BY j.created_at DESC LIMIT ?"
    return [dict(r) for r in db().execute(sql, (*args, limit)).fetchall()]


def requeue_interrupted():
    """Jobs left running when the app stopped go back to the queue."""
    with db() as conn:
        conn.execute("UPDATE jobs SET status = 'queued', progress = 0 WHERE status = 'running'")
    return [r["id"] for r in db().execute(
        "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at").fetchall()]
