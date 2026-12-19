#!/usr/bin/env python3
"""
Whisper Transcriber Pro XL — Web App
A Flask server providing a browser-based UI for transcribing audio/video
files locally using Whisper, with noise reduction, voice enhancement,
Prometheus metrics, and a password-protected login screen.

Run with:
    python3 app.py

Then open:
    http://127.0.0.1:5000

Set a password via environment variable before running:
    export APP_PASSWORD="your-password-here"
If APP_PASSWORD is not set, a random one-time password is generated and
printed at start-up. Set SECRET_KEY too so logins survive a restart.
"""

import logging
import os
import secrets
import uuid
from functools import wraps

from flask import (Flask, request, jsonify, render_template, render_template_string, session,
                   redirect, url_for, send_file, abort, Response)

import diarize
import engine
import exports
import formatting
import jobs
import metrics
import review
import store

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    # Uploads larger than this are rejected (default 2 GB).
    MAX_CONTENT_LENGTH=int(os.environ.get("MAX_UPLOAD_MB", "2048")) * 1024 * 1024,
)

_PASSWORD_FROM_ENV = bool(os.environ.get("APP_PASSWORD"))
APP_PASSWORD = os.environ.get("APP_PASSWORD") or secrets.token_urlsafe(12)

# Only these Whisper models can be requested from the browser.
ALLOWED_MODELS = set(engine.MODEL_PROFILES)

try:
    from prometheus_flask_exporter import PrometheusMetrics
    PrometheusMetrics(app)
except ImportError:
    pass
metrics.register_gpu_metrics()

def current_user():
    return session.get("user")


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user().get("role") != "admin":
            abort(403)
        return f(*args, **kwargs)
    return decorated


def ensure_admin():
    """First run: create an 'admin' account with APP_PASSWORD."""
    if store.count_users() == 0:
        store.create_user("admin", APP_PASSWORD, role="admin")
        store.log("user_created", username="system", details={"user": "admin", "role": "admin"})


LOGIN_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Whisper Transcriber — Sign In</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="{{ url_for('static', filename='theme.css') }}">
<style>
  body { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 40px 20px; }
  .brand { margin-bottom: 28px; }
  .login-card { width: 100%; max-width: 420px; padding: 38px 38px 32px; }
  .chip { margin-bottom: 18px; }
  h1 { font-size: 40px; line-height: 1.1; margin-bottom: 8px; }
  .tagline { color: var(--ink-2); font-size: 14.5px; margin-bottom: 26px; }
  .field { margin-bottom: 16px; }
  .notice { margin-bottom: 16px; }
  .signin-btn { width: 100%; padding: 13px; margin-top: 8px; font-size: 15px; }
  .footer-note { display: flex; align-items: center; gap: 8px; justify-content: center; color: var(--muted);
    font-size: 12.5px; margin-top: 22px; }
  .footer-note svg { width: 14px; height: 14px; flex-shrink: 0; }
</style>
</head>
<body>
  <div class="brand">
    <span class="brand-mark"><svg viewBox="0 0 20 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M2 7.5v3M6 5v8M10 2v14M14 5.5v7M18 8v2"/></svg></span>
    Whisper Transcriber
  </div>

  <div class="login-card card">
    <span class="chip">Private, on-device transcription</span>
    <h1>Welcome back</h1>
    <p class="tagline">Sign in to your transcription studio.</p>

    {% if error %}
    <div class="notice notice-error">{{ error }}</div>
    {% endif %}

    <form method="POST">
      <div class="field">
        <label class="field-label" for="username">Username</label>
        <input type="text" id="username" name="username" autocomplete="username" autofocus required>
      </div>
      <div class="field">
        <label class="field-label" for="password">Password</label>
        <input type="password" id="password" name="password" autocomplete="current-password" required>
      </div>
      <button type="submit" class="btn btn-primary signin-btn">Sign in</button>
    </form>
  </div>

  <div class="footer-note">
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg>
    Audio is processed on this machine and never leaves it.
  </div>
</body>
</html>
"""


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Whisper Transcriber</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="{{ url_for('static', filename='theme.css') }}">
<style>
  .topbar { border-bottom: 1px solid var(--line); }
  .topbar-inner { max-width: 820px; margin: 0 auto; padding: 14px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .nav { display: flex; align-items: center; gap: 4px; }
  .nav { gap: 6px; }
  .nav .btn { padding: 8px 16px; font-size: 14px; }
  .nav .who { color: var(--muted); font-size: 14px; margin-right: 8px; }

  .wrap { max-width: 820px; margin: 0 auto; padding: 44px 24px 72px; }
  .intro .chip { margin-bottom: 18px; }
  .intro h1 { font-size: 56px; line-height: 1.05; margin-bottom: 14px; }
  .intro p { color: var(--ink-2); font-size: 16.5px; max-width: 540px; margin-bottom: 32px; }

  .card { padding: 30px; }
  .card + .card { margin-top: 20px; }
  .section-title { font-weight: 400; font-size: 22px; margin-bottom: 14px; }

  .dropzone {
    border: 1.5px dashed #c4c1ba;
    border-radius: 18px;
    padding: 36px 20px;
    text-align: center;
    cursor: pointer;
    background: rgba(255, 255, 255, 0.45);
    transition: border-color 0.15s, background 0.15s;
  }
  .dropzone:hover { border-color: var(--ink); background: rgba(255, 255, 255, 0.75); }
  .dropzone.dragover { border-color: var(--accent); background: var(--accent-soft); }
  .dropzone .icon { width: 44px; height: 44px; border-radius: 50%; margin: 0 auto 12px;
    background: var(--ink); color: #fff; display: flex; align-items: center; justify-content: center; }
  .dropzone .icon svg { width: 22px; height: 22px; }
  .dropzone .main-text { font-weight: 600; font-size: 15px; }
  .dropzone .main-text u { color: var(--ink); text-decoration-thickness: 1px; text-underline-offset: 3px; }
  .dropzone .sub-text { color: var(--muted); font-size: 13px; margin-top: 4px; }
  #fileInput { display: none; }

  .file-picked {
    margin-top: 12px;
    background: #fff;
    border-radius: 999px;
    padding: 9px 18px;
    font-size: 14px;
    display: none;
    align-items: center;
    justify-content: space-between;
  }
  .file-picked .fname { font-weight: 500; overflow-wrap: anywhere; }
  .file-picked #clearFile { cursor: pointer; color: var(--muted); padding: 0 4px; font-size: 18px; line-height: 1; }
  .file-picked #clearFile:hover { color: var(--danger); }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 20px; }
  @media (max-width: 620px) { .grid-2 { grid-template-columns: 1fr; } }

  .toggle-row {
    display: flex; align-items: center; justify-content: space-between; gap: 14px;
    margin-top: 20px; padding: 14px 18px;
    background: rgba(255, 255, 255, 0.55);
    border: 1px solid var(--glass-line);
    border-radius: var(--radius);
  }
  .toggle-row .title { display: block; font-size: 14px; font-weight: 600; }
  .toggle-row small { display: block; color: var(--muted); font-size: 13px; margin-top: 1px; }
  .switch { position: relative; width: 42px; height: 24px; flex-shrink: 0; }
  .switch input { opacity: 0; width: 0; height: 0; position: absolute; }
  .slider { position: absolute; inset: 0; cursor: pointer; background: var(--line-strong);
    border-radius: 24px; transition: background 0.2s; }
  .slider:before { content: ""; position: absolute; width: 18px; height: 18px; left: 3px; top: 3px;
    background: #fff; border-radius: 50%; box-shadow: 0 1px 2px rgba(0,0,0,0.15); transition: transform 0.2s; }
  .switch input:checked + .slider { background: var(--ink); }
  .switch input:checked + .slider:before { transform: translateX(18px); }
  .switch input:focus-visible + .slider { box-shadow: 0 0 0 3px rgba(18, 18, 18, 0.15); }

  .transcribe-btn { width: 100%; margin-top: 24px; padding: 14px; font-size: 16px; }
  .spinner { width: 16px; height: 16px; border: 2px solid rgba(255,255,255,0.45); border-top-color: #fff;
    border-radius: 50%; animation: spin 0.8s linear infinite; display: none; }
  @keyframes spin { to { transform: rotate(360deg); } }

  .status-text { text-align: center; font-size: 13.5px; color: var(--ink-2); margin-top: 12px; display: none; }
  .error-text { margin-top: 14px; display: none; background: var(--danger-soft); color: var(--danger);
    border-radius: var(--radius); padding: 10px 14px; font-size: 13.5px; }

  .result-label { display: none; font-weight: 400; font-size: 22px; letter-spacing: -0.02em; margin: 30px 0 12px; }
  .result-box {
    display: none;
    background: rgba(255, 255, 255, 0.7);
    border: 1px solid var(--glass-line);
    border-radius: 18px;
    padding: 20px 22px;
    min-height: 90px;
    font-size: 15px;
    line-height: 1.75;
    white-space: pre-wrap;
    color: var(--ink);
    max-height: 520px;
    overflow: auto;
  }
  .result-box.formatted { white-space: normal; padding: 6px 22px; }
  .para { display: flex; gap: 16px; padding: 12px 0; }
  .para.turn { border-top: 1px solid var(--line); padding-top: 16px; }
  .para.turn:first-child { border-top: none; }
  .para .ts {
    flex: 0 0 auto; font: 12px/1.75 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted); padding-top: 1px; min-width: 64px;
  }
  .para .body { flex: 1; text-wrap: pretty; }
  .para .spk { display: block; font-weight: 600; color: var(--ink); font-size: 13px;
    letter-spacing: 0.01em; margin-bottom: 2px; }
  .result-actions { display: flex; flex-wrap: wrap; gap: 10px; }
  .export-format { display: none; margin-top: 14px; flex: 1 1 220px; width: auto; border-radius: 999px; padding-left: 18px; }
  .save-btn { display: none; margin-top: 14px; text-align: center; flex: 0 0 auto; }
  .review-link { flex: 1 1 100%; padding: 12px; }

  .job-list { display: flex; flex-direction: column; }
  .job-list:empty::before { content: "Nothing yet. Your transcripts will appear here."; color: var(--muted); font-size: 14px; }
  .job-item { display: flex; justify-content: space-between; align-items: center; gap: 12px;
    padding: 11px 4px; border-top: 1px solid var(--line); cursor: pointer; font-size: 14px; }
  .job-item:first-child { border-top: none; }
  .job-item:hover { color: var(--ink-2); }
  .job-item .meta { white-space: nowrap; font-size: 12px; font-weight: 600; color: var(--ink-2);
    background: #fff; border-radius: 999px; padding: 4px 12px; text-transform: capitalize; }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="/">
      <span class="brand-mark"><svg viewBox="0 0 20 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M2 7.5v3M6 5v8M10 2v14M14 5.5v7M18 8v2"/></svg></span>
      Whisper Transcriber
    </a>
    <nav class="nav">
      <span class="who">{{ session.user.username }}</span>
      {% if session.user.role == 'admin' %}<a href="/admin/users" class="btn btn-quiet">Users</a>{% endif %}
      <a href="/logout" class="btn btn-primary">Sign out</a>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="intro">
    <span class="chip">Runs on this machine · nothing is uploaded</span>
    <h1>Transcription studio</h1>
    <p>Add a recording and get a transcript you can check, edit and export.</p>
  </div>

  <section class="card">
    <div class="dropzone" id="dropzone">
      <div class="icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/></svg></div>
      <div class="main-text">Drop a recording here or <u>browse</u></div>
      <div class="sub-text">MP3, WAV, M4A or MP4</div>
      <input type="file" id="fileInput" accept="audio/*,video/*">
    </div>

    <div class="file-picked" id="filePicked">
      <span class="fname" id="fileName"></span>
      <span id="clearFile" title="Remove file">&times;</span>
    </div>

    <div class="grid-2">
      <div class="controls">
        <label class="field-label" for="projectInput">Project</label>
        <input type="text" id="projectInput" placeholder="e.g. Seasoning taste test, Leeds" list="projectList">
        <datalist id="projectList"></datalist>
      </div>
      <div class="controls">
        <label class="field-label" for="modelSelect">Accuracy</label>
        <select id="modelSelect">
          <option value="base">Base — fast, good accuracy</option>
          <option value="small">Small — slower, better accuracy</option>
          <option value="large-v3-turbo">Large v3 Turbo — fast, high accuracy</option>
          <option value="large-v3">Large v3 — slowest, best accuracy and accents</option>
          <option value="tiny">Tiny — fastest, lowest accuracy</option>
        </select>
      </div>
    </div>

    <div class="grid-2">
      <div class="controls">
        <label class="field-label" for="speakerSelect">Speakers</label>
        <select id="speakerSelect">
          <option value="off">Off — one block of text</option>
          <option value="focus_group">Focus group — Moderator, R1, R2…</option>
          <option value="interview">Interview — Interviewer, Participant</option>
          <option value="generic">Generic — Speaker 1, Speaker 2…</option>
        </select>
      </div>
      <div class="controls">
        <label class="field-label" for="numSpeakers">Number of speakers (optional)</label>
        <input type="number" id="numSpeakers" min="1" max="20" placeholder="Detect automatically">
      </div>
    </div>

    <div class="toggle-row">
      <div class="label-text">
        <span class="title">Clean up audio first</span>
        <small>Reduces background noise and evens out volume</small>
      </div>
      <label class="switch">
        <input type="checkbox" id="enhanceToggle" checked aria-label="Clean up audio first">
        <span class="slider"></span>
      </label>
    </div>

    <button class="btn btn-primary transcribe-btn" id="transcribeBtn">
      <span class="spinner" id="spinner"></span>
      <span id="btnText">Transcribe</span>
    </button>

    <div class="status-text" id="statusText">Processing... this may take a moment depending on file length.</div>
    <div class="error-text" id="errorText"></div>

    <div class="result-label" id="resultLabel">Transcript</div>
    <div class="result-box" id="resultBox"></div>

    <div class="result-actions">
      <select id="exportFormat" class="export-format" aria-label="Export format">
        <option value="docx">Word document (.docx)</option>
        <option value="txt">Plain text with timestamps (.txt)</option>
        <option value="srt">Subtitles (.srt)</option>
        <option value="vtt">Web subtitles (.vtt)</option>
        <option value="csv">Spreadsheet (.csv)</option>
        <option value="maxqda">MAXQDA transcript (.txt)</option>
      </select>
      <button class="btn save-btn" id="saveBtn">Download</button>
      <a class="btn btn-primary save-btn review-link" id="reviewLink" href="#">Review and edit with audio</a>
    </div>
  </section>

  <section class="card">
    <h2 class="section-title">Recent transcripts</h2>
    <div id="jobList" class="job-list"></div>
  </section>
</main>

<script>
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const filePicked = document.getElementById('filePicked');
  const fileName = document.getElementById('fileName');
  const clearFile = document.getElementById('clearFile');
  const transcribeBtn = document.getElementById('transcribeBtn');
  const spinner = document.getElementById('spinner');
  const btnText = document.getElementById('btnText');
  const statusText = document.getElementById('statusText');
  const errorText = document.getElementById('errorText');
  const resultBox = document.getElementById('resultBox');
  const resultLabel = document.getElementById('resultLabel');
  const saveBtn = document.getElementById('saveBtn');
  const modelSelect = document.getElementById('modelSelect');
  const enhanceToggle = document.getElementById('enhanceToggle');

  let selectedFile = null;
  let lastTranscript = '';
  let lastFileName = null;
  let lastJobId = null;

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', (e) => { if (e.target.files.length) handleFile(e.target.files[0]); });
  clearFile.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedFile = null;
    filePicked.style.display = 'none';
    fileInput.value = '';
  });

  function handleFile(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    filePicked.style.display = 'flex';
  }

  transcribeBtn.addEventListener('click', async () => {
    if (!selectedFile) { showError('Please select an audio or video file first.'); return; }

    errorText.style.display = 'none';
    resultBox.style.display = 'none';
    resultLabel.style.display = 'none';
    saveBtn.style.display = 'none';
    document.getElementById('exportFormat').style.display = 'none';
    document.getElementById('reviewLink').style.display = 'none';

    transcribeBtn.disabled = true;
    spinner.style.display = 'inline-block';
    btnText.textContent = 'Transcribing…';
    statusText.style.display = 'block';

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('project', document.getElementById('projectInput').value);
    formData.append('model', modelSelect.value);
    formData.append('enhance', enhanceToggle.checked ? 'true' : 'false');
    formData.append('speakers', document.getElementById('speakerSelect').value);
    formData.append('num_speakers', document.getElementById('numSpeakers').value);

    try {
      const response = await fetch('/api/jobs', { method: 'POST', body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Something went wrong.');
      refreshJobs();
      await waitForJob(data.id);
    } catch (err) {
      showError(err.message);
    } finally {
      transcribeBtn.disabled = false;
      spinner.style.display = 'none';
      btnText.textContent = 'Transcribe';
      statusText.style.display = 'none';
    }
  });

  saveBtn.addEventListener('click', () => {
    if (!lastJobId) return;
    const fmt = document.getElementById('exportFormat').value;
    window.location.href = '/api/jobs/' + lastJobId + '/export/' + fmt;
  });

  async function waitForJob(id) {
    while (true) {
      const job = await (await fetch('/api/jobs/' + id)).json();
      if (job.status === 'done') { showJob(job); refreshJobs(); return; }
      if (job.status === 'failed') { refreshJobs(); throw new Error(job.error || 'Transcription failed.'); }
      statusText.textContent = job.status === 'queued'
        ? 'Waiting in the queue...'
        : 'Transcribing... ' + Math.round(job.progress * 100) + '%';
      await new Promise(r => setTimeout(r, 2000));
    }
  }

  function showJob(job) {
    lastTranscript = job.text || '';
    lastFileName = job.filename;
    lastJobId = job.id;
    document.getElementById('exportFormat').style.display = 'block';
    renderTranscript(job);
    errorText.style.display = 'none';
    if (job.flagged) {
      showError(job.flagged + ' passage(s) flagged for review (low confidence or possible invented text).');
    }
    resultBox.style.display = 'block';
    resultLabel.style.display = 'block';
    saveBtn.style.display = 'block';
    const reviewLink = document.getElementById('reviewLink');
    reviewLink.href = '/review/' + job.id;
    reviewLink.style.display = 'block';
  }

  function fmtTime(sec) {
    const s = Math.floor(sec);
    const pad = n => String(n).padStart(2, '0');
    return pad(Math.floor(s / 3600)) + ':' + pad(Math.floor(s % 3600 / 60)) + ':' + pad(s % 60);
  }

  // One block per paragraph: timestamp on the left, speaker name at the start of each turn.
  function renderTranscript(job) {
    const paras = job.paragraphs || [];
    if (!paras.length) {
      resultBox.classList.remove('formatted');
      resultBox.textContent = lastTranscript;
      return;
    }
    resultBox.classList.add('formatted');
    resultBox.replaceChildren(...paras.map(p => {
      const row = document.createElement('div');
      row.className = 'para' + (p.speaker && p.new_turn ? ' turn' : '');
      const ts = document.createElement('span');
      ts.className = 'ts';
      ts.textContent = fmtTime(p.start);
      const body = document.createElement('div');
      body.className = 'body';
      if (p.speaker && p.new_turn) {
        const spk = document.createElement('span');
        spk.className = 'spk';
        spk.textContent = p.speaker;
        body.append(spk);
      }
      body.append(document.createTextNode(p.text));
      row.append(ts, body);
      return row;
    }));
  }

  async function openJob(id) {
    const job = await (await fetch('/api/jobs/' + id)).json();
    if (job.status === 'done') showJob(job);
    else if (job.status === 'failed') showError(job.error || 'Transcription failed.');
  }

  async function refreshJobs() {
    const list = document.getElementById('jobList');
    const jobsData = await (await fetch('/api/jobs')).json();
    list.replaceChildren(...jobsData.map(j => {
      const row = document.createElement('div');
      row.className = 'job-item';
      const name = document.createElement('span');
      name.textContent = j.project + ' · ' + j.filename;
      const meta = document.createElement('span');
      meta.className = 'meta';
      meta.textContent = j.status === 'running' ? Math.round(j.progress * 100) + '%' : j.status;
      row.append(name, meta);
      row.addEventListener('click', () => openJob(j.id));
      return row;
    }));
    const projects = await (await fetch('/api/projects')).json();
    document.getElementById('projectList').replaceChildren(...projects.map(p => {
      const o = document.createElement('option'); o.value = p.name; return o;
    }));
  }
  refreshJobs();

  function showError(msg) {
    errorText.textContent = msg;
    errorText.style.display = 'block';
  }
</script>

</body>
</html>
"""


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File is too large."}), 413


@app.route("/login", methods=["GET", "POST"])
def login():
    ensure_admin()
    error = None
    if request.method == "POST":
        user = store.check_user(request.form.get("username", ""), request.form.get("password", ""))
        if user:
            session.clear()
            session["user"] = {"username": user["username"], "role": user["role"]}
            store.log("login", username=user["username"])
            return redirect(url_for("index"))
        error = "Incorrect username or password. Try again."
    return render_template_string(LOGIN_PAGE, error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/admin/users", methods=["GET", "POST"])
@admin_required
def admin_users():
    message = error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role = "admin" if request.form.get("role") == "admin" else "member"
        if not username or len(username) > 60:
            error = "Enter a username."
        elif len(password) < 10:
            error = "Passwords need at least 10 characters."
        elif request.form.get("action") == "reset":
            store.set_password(username, password)
            store.log("password_reset", username=current_user()["username"], details={"user": username})
            message = f"Password reset for {username}."
        else:
            try:
                store.create_user(username, password, role)
            except Exception:
                error = "That username is taken."
            else:
                store.log("user_created", username=current_user()["username"],
                          details={"user": username, "role": role})
                message = f"Created {username}."
    return render_template("users.html", users=store.list_users(), message=message, error=error)


@app.route("/")
@login_required
def index():
    return render_template_string(HTML_PAGE)


def _api_login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user():
            return jsonify({"error": "Please sign in."}), 401
        return f(*args, **kwargs)
    return decorated


@app.route("/api/jobs", methods=["POST"])
@_api_login_required
def create_job():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    uploaded_file = request.files["file"]
    if uploaded_file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    model_name = request.form.get("model", "base")
    if model_name not in ALLOWED_MODELS:
        return jsonify({"error": "Unknown model."}), 400
    speakers = request.form.get("speakers", "off")
    if speakers != "off" and speakers not in diarize.ROLE_TEMPLATES:
        return jsonify({"error": "Unknown speaker option."}), 400
    if speakers != "off" and not diarize.available():
        return jsonify({"error": "Speaker labels need pyannote: pip install -r requirements-diarization.txt"}), 400
    try:
        num_speakers = int(request.form.get("num_speakers") or 0) or None
    except ValueError:
        return jsonify({"error": "Number of speakers must be a whole number."}), 400

    options = {
        "model": model_name,
        "enhance": request.form.get("enhance", "true") == "true",
        "speakers": speakers,
        "num_speakers": num_speakers,
    }
    # keep the original media: the review editor plays it back
    suffix = os.path.splitext(uploaded_file.filename)[1].lower()[:10] or ".bin"
    media_path = os.path.join(store.media_dir(), uuid.uuid4().hex + suffix)
    uploaded_file.save(media_path)
    media_hash = store.sha256_file(media_path)
    username = current_user()["username"]

    project_id = store.get_or_create_project(request.form.get("project", ""))
    filename = os.path.basename(uploaded_file.filename)
    job_id = store.create_job(project_id, filename, media_path, options,
                              media_sha256=media_hash, created_by=username)
    store.log("uploaded", job_id, username, media_hash,
              {"filename": filename, "bytes": os.path.getsize(media_path), "options": options})
    jobs.submit(job_id)
    return jsonify({"id": job_id, "status": "queued"}), 202


@app.route("/api/jobs")
@_api_login_required
def list_jobs():
    return jsonify(store.list_jobs(request.args.get("project")))


@app.route("/api/jobs/<job_id>")
@_api_login_required
def get_job(job_id):
    job = store.get_job(job_id)
    if not job:
        return jsonify({"error": "Not found."}), 404
    job.pop("media_path", None)
    current = job["edited"] or job["transcript"]
    job["draft"] = job.pop("transcript")
    job.pop("edited")
    job["transcript"] = current
    job["has_edits"] = job["edited_at"] is not None
    job["signed_off"] = job["signed_off_at"] is not None
    if current:
        job["flagged"] = sum(1 for seg in current["segments"] if seg["flags"])
        job["paragraphs"] = [
            {k: para[k] for k in ("start", "speaker", "new_turn", "text")}
            for para in formatting.paragraphs(current["segments"], current.get("speaker_names"),
                                             current.get("language"))
        ]
    return jsonify(job)


@app.route("/api/jobs/<job_id>/transcript", methods=["PUT"])
@_api_login_required
def save_transcript(job_id):
    job = store.get_job(job_id)
    if not job:
        return jsonify({"error": "Not found."}), 404
    if job["status"] != "done":
        return jsonify({"error": "This transcript is not finished yet."}), 409
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Expected JSON."}), 400
    previous = job["edited"] or job["transcript"]
    try:
        transcript, text = review.apply_edits(previous, payload)
    except review.EditError as e:
        return jsonify({"error": str(e)}), 400
    store.save_edit(job_id, transcript, text)
    store.log("edited", job_id, current_user()["username"], store.sha256_json(transcript),
              review.diff(previous, transcript))
    return jsonify({"ok": True, "text": text, "transcript": transcript})


@app.route("/api/jobs/<job_id>/signoff", methods=["POST"])
@_api_login_required
def sign_off(job_id):
    job = store.get_job(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Not found."}), 404
    current = job["edited"] or job["transcript"]
    username = current_user()["username"]
    store.sign_off(job_id, username)
    store.log("signed_off", job_id, username, store.sha256_json(current))
    return jsonify({"ok": True, "signed_off_by": username})


@app.route("/api/jobs/<job_id>/audit")
@_api_login_required
def audit(job_id):
    if not store.get_job(job_id, full=False):
        return jsonify({"error": "Not found."}), 404
    return jsonify(store.audit_trail(job_id))


@app.route("/api/jobs/<job_id>/export/<fmt>")
@_api_login_required
def export_job(job_id, fmt):
    if fmt not in exports.FORMATS:
        return jsonify({"error": "Unknown format."}), 400
    job = store.get_job(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Not found."}), 404
    transcript = job["edited"] or job["transcript"]
    version_hash = store.sha256_json(transcript)
    meta = {"filename": job["filename"], "project": job["project"],
            "reviewed": job["signed_off_at"] is not None,
            "signed_off_by": job["signed_off_by"], "signed_off_at": job["signed_off_at"],
            "media_sha256": job["media_sha256"], "transcript_sha256": version_hash,
            "draft_sha256": store.sha256_json(job["transcript"]),
            "edited": job["edited"] is not None, "audit": store.audit_trail(job_id)}
    data, mime, ext = exports.export(fmt, transcript, meta)
    store.log("exported", job_id, current_user()["username"], version_hash, {"format": fmt})
    base = os.path.splitext(job["filename"])[0] or "transcript"
    safe = "".join(c if c.isalnum() or c in " -_." else "_" for c in base).strip() or "transcript"
    return Response(data, mimetype=mime, headers={
        "Content-Disposition": f'attachment; filename="{safe}.{ext}"'})


@app.route("/review/<job_id>")
@login_required
def review_page(job_id):
    job = store.get_job(job_id, full=False)
    if not job:
        abort(404)
    return render_template("review.html", job_id=job_id, filename=job["filename"])


@app.route("/api/projects")
@_api_login_required
def list_projects():
    return jsonify(store.list_projects())


@app.route("/media/<job_id>")
@login_required
def media(job_id):
    job = store.get_job(job_id, full=False)
    if not job or not os.path.exists(job["media_path"]):
        abort(404)
    return send_file(job["media_path"], conditional=True)


if __name__ == "__main__":
    print("\n🚀 Starting Whisper Transcriber Pro XL...")
    port = int(os.environ.get("APP_PORT", "5000"))
    print(f"   Open your browser to: http://127.0.0.1:{port}")
    if _PASSWORD_FROM_ENV:
        print("   Login password: set from APP_PASSWORD\n")
    else:
        print(f"   APP_PASSWORD not set. One-time password: {APP_PASSWORD}\n")
    # Prometheus polls /metrics every few seconds; keep those out of the log
    logging.getLogger("werkzeug").addFilter(
        lambda record: "GET /metrics" not in record.getMessage())
    jobs.resume_pending()
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
