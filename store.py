"""
Local storage: SQLite for projects and jobs, a folder for uploaded media.

Everything lives under DATA_DIR (default ./data). Nothing leaves the machine.
"""

import hashlib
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
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',   -- admin or member
    created_at REAL NOT NULL
);
-- Append-only record of who did what to each recording and transcript.
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    username TEXT,
    action TEXT NOT NULL,
    sha256 TEXT,                   -- hash of the file or transcript version acted on
    details TEXT,
    at REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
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
    for col, typ in (("edited", "TEXT"), ("edited_at", "REAL"), ("media_sha256", "TEXT"),
                     ("created_by", "TEXT"), ("signed_off_by", "TEXT"), ("signed_off_at", "REAL")):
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


def create_job(project_id: str, filename: str, media_path: str, options: dict,
               media_sha256: Optional[str] = None, created_by: Optional[str] = None) -> str:
    jid = uuid.uuid4().hex
    with db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, project_id, filename, media_path, options, status, created_at,"
            " media_sha256, created_by) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)",
            (jid, project_id, filename, media_path, json.dumps(options), time.time(),
             media_sha256, created_by))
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
    """Save a reviewed version. Any edit cancels an earlier sign-off."""
    with db() as conn:
        conn.execute("UPDATE jobs SET edited = ?, edited_at = ?, text = ?,"
                     " signed_off_by = NULL, signed_off_at = NULL WHERE id = ?",
                     (json.dumps(transcript), time.time(), text, job_id))


def sign_off(job_id: str, username: str):
    with db() as conn:
        conn.execute("UPDATE jobs SET signed_off_by = ?, signed_off_at = ? WHERE id = ?",
                     (username, time.time(), job_id))


# --- hashing -----------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    """Stable hash of a transcript version."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# --- audit log -----------------------------------------------------------------

def log(action: str, job_id: Optional[str] = None, username: Optional[str] = None,
        sha256: Optional[str] = None, details: Optional[dict] = None):
    with db() as conn:
        conn.execute("INSERT INTO audit_log (job_id, username, action, sha256, details, at)"
                     " VALUES (?, ?, ?, ?, ?, ?)",
                     (job_id, username, action, sha256,
                      json.dumps(details, ensure_ascii=False) if details else None, time.time()))


def audit_trail(job_id: str):
    rows = db().execute("SELECT * FROM audit_log WHERE job_id = ? ORDER BY id", (job_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["details"] = json.loads(d["details"]) if d["details"] else None
        out.append(d)
    return out


# --- users -----------------------------------------------------------------------

def count_users() -> int:
    return db().execute("SELECT COUNT(*) FROM users").fetchone()[0]


def create_user(username: str, password: str, role: str = "member") -> str:
    from werkzeug.security import generate_password_hash
    uid = uuid.uuid4().hex
    with db() as conn:
        conn.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                     (uid, username.strip(), generate_password_hash(password), role, time.time()))
    return uid


def check_user(username: str, password: str) -> Optional[dict]:
    from werkzeug.security import check_password_hash
    row = db().execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if row and check_password_hash(row["password_hash"], password):
        return {"id": row["id"], "username": row["username"], "role": row["role"]}
    return None


def list_users():
    return [dict(r) for r in db().execute(
        "SELECT id, username, role, created_at FROM users ORDER BY created_at").fetchall()]


def set_password(username: str, password: str):
    from werkzeug.security import generate_password_hash
    with db() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE username = ?",
                     (generate_password_hash(password), username))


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
