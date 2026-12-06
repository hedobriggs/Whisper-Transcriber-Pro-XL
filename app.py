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
    metrics = PrometheusMetrics(app)
except ImportError:
    pass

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
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #05060f;
    overflow: hidden;
    position: relative;
  }
  .bg-glow {
    position: fixed;
    width: 600px;
    height: 600px;
    border-radius: 50%;
    filter: blur(120px);
    opacity: 0.35;
    z-index: 0;
  }
  .glow-1 { background: #6c5ce7; top: -200px; left: -150px; animation: float1 12s ease-in-out infinite; }
  .glow-2 { background: #00cec9; bottom: -200px; right: -150px; animation: float2 14s ease-in-out infinite; }
  @keyframes float1 { 0%,100% { transform: translate(0,0);} 50% { transform: translate(60px,40px);} }
  @keyframes float2 { 0%,100% { transform: translate(0,0);} 50% { transform: translate(-50px,-30px);} }

  .login-card {
    position: relative;
    z-index: 1;
    width: 100%;
    max-width: 380px;
    padding: 40px 36px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    animation: rise 0.6s ease;
  }
  @keyframes rise { from { opacity: 0; transform: translateY(16px);} to { opacity: 1; transform: translateY(0);} }

  .logo-badge {
    width: 56px;
    height: 56px;
    border-radius: 16px;
    background: linear-gradient(135deg, #6c5ce7, #00cec9);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    margin: 0 auto 22px;
    box-shadow: 0 10px 30px rgba(108,92,231,0.4);
  }
  h1 {
    text-align: center;
    color: #fff;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 6px;
    letter-spacing: -0.02em;
  }
  p.tagline {
    text-align: center;
    color: #7a819c;
    font-size: 13px;
    margin-bottom: 30px;
  }
  .field {
    margin-bottom: 16px;
  }
  .field label {
    display: block;
    color: #a9b0c9;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 8px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
  }
  .field input {
    width: 100%;
    padding: 13px 14px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    color: #fff;
    font-size: 14px;
    outline: none;
    transition: all 0.2s;
  }
  .field input:focus {
    border-color: #6c5ce7;
    background: rgba(108,92,231,0.08);
    box-shadow: 0 0 0 3px rgba(108,92,231,0.15);
  }
  .field input::placeholder { color: #4d5470; }

  .signin-btn {
    width: 100%;
    padding: 14px;
    margin-top: 8px;
    background: linear-gradient(135deg, #6c5ce7, #00b8d4);
    border: none;
    border-radius: 10px;
    color: #fff;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.02em;
    cursor: pointer;
    transition: all 0.2s;
    box-shadow: 0 8px 24px rgba(108,92,231,0.35);
  }
  .signin-btn:hover { transform: translateY(-1px); box-shadow: 0 12px 28px rgba(108,92,231,0.45); }
  .signin-btn:active { transform: translateY(0); }

  .error-msg {
    background: rgba(255,107,107,0.1);
    border: 1px solid rgba(255,107,107,0.3);
    color: #ff8080;
    font-size: 13px;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 16px;
    text-align: center;
  }
  .footer-note {
    text-align: center;
    color: #4d5470;
    font-size: 11px;
    margin-top: 24px;
  }
</style>
</head>
<body>
  <div class="bg-glow glow-1"></div>
  <div class="bg-glow glow-2"></div>

  <div class="login-card">
    <div class="logo-badge">🎙️</div>
    <h1>Whisper Transcriber</h1>
    <p class="tagline">Sign in to access the transcription studio</p>

    {% if error %}
    <div class="error-msg">{{ error }}</div>
    {% endif %}

    <form method="POST">
      <div class="field">
        <label>Username</label>
        <input type="text" name="username" placeholder="Enter your username" autocomplete="username" autofocus required>
      </div>
      <div class="field">
        <label>Password</label>
        <input type="password" name="password" placeholder="Enter your password" required>
      </div>
      <button type="submit" class="signin-btn">Sign In</button>
    </form>

    <div class="footer-note">Processed entirely on-device · Nothing leaves this server</div>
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
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    min-height: 100vh;
    background: #05060f;
    color: #eee;
    position: relative;
    overflow-x: hidden;
  }
  .bg-glow {
    position: fixed;
    width: 700px;
    height: 700px;
    border-radius: 50%;
    filter: blur(140px);
    opacity: 0.28;
    z-index: 0;
    pointer-events: none;
  }
  .glow-1 { background: #6c5ce7; top: -250px; left: -200px; animation: float1 16s ease-in-out infinite; }
  .glow-2 { background: #00cec9; bottom: -250px; right: -200px; animation: float2 18s ease-in-out infinite; }
  @keyframes float1 { 0%,100% { transform: translate(0,0);} 50% { transform: translate(80px,50px);} }
  @keyframes float2 { 0%,100% { transform: translate(0,0);} 50% { transform: translate(-60px,-40px);} }

  .topbar {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 32px;
    max-width: 720px;
    margin: 0 auto;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .brand .badge {
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, #6c5ce7, #00cec9);
    display: flex; align-items: center; justify-content: center; font-size: 15px;
  }
  .logout-link {
    color: #7a819c;
    font-size: 12px;
    text-decoration: none;
    padding: 7px 14px;
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
    transition: all 0.2s;
  }
  .logout-link:hover { background: rgba(255,255,255,0.06); color: #fff; }

  .wrap {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: center;
    padding: 20px 24px 60px;
  }

  .card {
    width: 100%;
    max-width: 620px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 22px;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    padding: 36px;
    box-shadow: 0 25px 70px rgba(0,0,0,0.5);
    animation: rise 0.5s ease;
  }
  @keyframes rise { from { opacity: 0; transform: translateY(14px);} to { opacity: 1; transform: translateY(0);} }

  h1 {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-bottom: 6px;
    background: linear-gradient(135deg, #fff, #b8bce0);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  p.subtitle { color: #7a819c; font-size: 14px; margin-bottom: 28px; }

  .dropzone {
    border: 2px dashed rgba(108,92,231,0.35);
    border-radius: 16px;
    padding: 44px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.25s ease;
    background: rgba(108,92,231,0.04);
  }
  .dropzone:hover { border-color: rgba(108,92,231,0.6); background: rgba(108,92,231,0.07); }
  .dropzone.dragover {
    border-color: #6c5ce7;
    background: rgba(108,92,231,0.12);
    transform: scale(1.01);
  }
  .dropzone .icon {
    font-size: 38px;
    margin-bottom: 10px;
    filter: drop-shadow(0 4px 12px rgba(108,92,231,0.4));
  }
  .dropzone .main-text { font-weight: 600; font-size: 15px; color: #fff; }
  .dropzone .sub-text { color: #7a819c; font-size: 12.5px; margin-top: 5px; }
  #fileInput { display: none; }

  .file-picked {
    margin-top: 14px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 13px;
    display: none;
    align-items: center;
    justify-content: space-between;
  }
  .file-picked .fname { display: flex; align-items: center; gap: 8px; color: #d8dbee; }

  .controls { margin-top: 22px; }
  .field-label {
    font-size: 11px;
    color: #7a819c;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
    margin-bottom: 8px;
    display: block;
  }
  select, .controls input {
    width: 100%;
    background: rgba(255,255,255,0.05);
    color: #eee;
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 14px;
    outline: none;
    cursor: pointer;
  }
  select:focus, .controls input:focus { border-color: #6c5ce7; }
  .controls input { cursor: text; }
  .controls + .controls { margin-top: 16px; }
  .controls select + .field-label { margin-top: 12px; }

  .toggle-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 16px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 14px 16px;
  }
  .toggle-row .label-text { display: flex; flex-direction: column; }
  .toggle-row .label-text span.title { font-size: 13px; font-weight: 600; color: #fff; }
  .toggle-row .label-text small { color: #7a819c; margin-top: 3px; font-size: 11.5px; }
  .switch { position: relative; width: 44px; height: 25px; flex-shrink: 0; margin-left: 14px; }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0;
    background-color: rgba(255,255,255,0.15);
    transition: 0.25s; border-radius: 25px;
  }
  .slider:before {
    position: absolute; content: ""; height: 19px; width: 19px; left: 3px; bottom: 3px;
    background-color: white; transition: 0.25s; border-radius: 50%;
  }
  input:checked + .slider { background: linear-gradient(135deg, #6c5ce7, #00cec9); }
  input:checked + .slider:before { transform: translateX(19px); }

  button.transcribe-btn {
    width: 100%;
    margin-top: 24px;
    background: linear-gradient(135deg, #6c5ce7, #00b8d4);
    color: white;
    border: none;
    padding: 16px;
    border-radius: 12px;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.02em;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    transition: all 0.2s;
    box-shadow: 0 10px 30px rgba(108,92,231,0.35);
  }
  button.transcribe-btn:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 14px 36px rgba(108,92,231,0.45); }
  button.transcribe-btn:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }

  .spinner {
    width: 16px; height: 16px;
    border: 2px solid rgba(255,255,255,0.4);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    display: none;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .status-text { text-align: center; font-size: 12.5px; color: #7a819c; margin-top: 12px; display: none; }
  .error-text {
    text-align: center; font-size: 13px; color: #ff8080; margin-top: 12px; display: none;
    background: rgba(255,107,107,0.08); border: 1px solid rgba(255,107,107,0.25);
    border-radius: 10px; padding: 10px;
  }

  .result-label {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
    color: #7a819c; margin: 26px 0 10px; display: none; font-weight: 600;
  }
  .export-format { display: none; margin-top: 14px; }
  .review-link { text-align: center; text-decoration: none; margin-top: 10px; }
  .job-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .job-item { display: flex; justify-content: space-between; gap: 12px; padding: 8px 12px;
    border-radius: 8px; background: rgba(255,255,255,0.04); cursor: pointer; font-size: 13px; color: #cfd3e6; }
  .job-item:hover { background: rgba(255,255,255,0.08); }
  .job-item .meta { color: #7a819c; white-space: nowrap; }
  .result-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 18px;
    min-height: 90px;
    font-size: 14px;
    line-height: 1.7;
    white-space: pre-wrap;
    display: none;
    color: #d8dbee;
    max-height: 520px;
    overflow-y: auto;
  }
  .result-box.formatted { white-space: normal; padding: 6px 22px; }
  .para { display: flex; gap: 14px; padding: 10px 0; }
  .para.turn { border-top: 1px solid rgba(255,255,255,0.06); padding-top: 14px; }
  .para.turn:first-child { border-top: none; }
  .para .ts {
    flex: 0 0 auto; font: 11.5px/1.7 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #7a819c; padding-top: 2px; min-width: 62px;
  }
  .para .body { flex: 1; text-wrap: pretty; }
  .para .spk { display: block; font-weight: 700; color: #a99cff; font-size: 12.5px;
    letter-spacing: 0.02em; margin-bottom: 2px; }

  .save-btn {
    margin-top: 14px;
    width: 100%;
    background: rgba(255,255,255,0.06);
    color: #eee;
    border: 1px solid rgba(255,255,255,0.12);
    padding: 13px;
    border-radius: 10px;
    font-size: 13.5px;
    font-weight: 600;
    cursor: pointer;
    display: none;
    transition: all 0.2s;
  }
  .save-btn:hover { background: rgba(255,255,255,0.1); }
</style>
</head>
<body>

<div class="bg-glow glow-1"></div>
<div class="bg-glow glow-2"></div>

<div class="topbar">
  <div class="brand">
    <div class="badge">🎙️</div>
    Whisper Transcriber
  </div>
  <span>
    {% if session.user.role == 'admin' %}<a href="/admin/users" class="logout-link">Users</a>{% endif %}
    <a href="/logout" class="logout-link">Sign Out ({{ session.user.username }})</a>
  </span>
</div>

<div class="wrap">
  <div class="card">
    <h1>Transcription Studio</h1>
    <p class="subtitle">Drop a file. We'll clean it up and transcribe it — entirely on this machine.</p>

    <div class="dropzone" id="dropzone">
      <div class="icon">📁</div>
      <div class="main-text">Drag & drop a file here</div>
      <div class="sub-text">or click to browse — MP3, WAV, MP4, M4A supported</div>
      <input type="file" id="fileInput" accept="audio/*,video/*">
    </div>

    <div class="file-picked" id="filePicked">
      <span class="fname"><span id="fileName"></span></span>
      <span id="clearFile" style="cursor:pointer; color:#ff8080;">✕</span>
    </div>

    <div class="controls">
      <span class="field-label">Project</span>
      <input type="text" id="projectInput" placeholder="e.g. Seasoning taste test, Leeds" list="projectList">
      <datalist id="projectList"></datalist>
    </div>

    <div class="controls">
      <span class="field-label">Model Size</span>
      <select id="modelSelect">
        <option value="base">Base — fast, good accuracy</option>
        <option value="small">Small — slower, better accuracy</option>
        <option value="large-v3-turbo">Large v3 Turbo — fast, high accuracy</option>
        <option value="large-v3">Large v3 — slowest, best accuracy and accents</option>
        <option value="tiny">Tiny — fastest, lowest accuracy</option>
      </select>
    </div>

    <div class="toggle-row">
      <div class="label-text">
        <span class="title">🔊 Enhance Audio</span>
        <small>Removes background noise & normalizes volume</small>
      </div>
      <label class="switch">
        <input type="checkbox" id="enhanceToggle" checked>
        <span class="slider"></span>
      </label>
    </div>

    <div class="controls">
      <span class="field-label">Speakers</span>
      <select id="speakerSelect">
        <option value="off">Off — one block of text</option>
        <option value="focus_group">Focus group — Moderator, R1, R2…</option>
        <option value="interview">Interview — Interviewer, Participant</option>
        <option value="generic">Generic — Speaker 1, Speaker 2…</option>
      </select>
      <span class="field-label">Number of speakers (optional)</span>
      <input type="number" id="numSpeakers" min="1" max="20" placeholder="Detect automatically">
    </div>

    <button class="transcribe-btn" id="transcribeBtn">
      <span class="spinner" id="spinner"></span>
      <span id="btnText">TRANSCRIBE</span>
    </button>

    <div class="status-text" id="statusText">Processing... this may take a moment depending on file length.</div>
    <div class="error-text" id="errorText"></div>

    <div class="result-label" id="resultLabel">Transcription</div>
    <div class="result-box" id="resultBox"></div>

    <select id="exportFormat" class="export-format">
      <option value="docx">Word document (.docx)</option>
      <option value="txt">Plain text with timestamps (.txt)</option>
      <option value="srt">Subtitles (.srt)</option>
      <option value="vtt">Web subtitles (.vtt)</option>
      <option value="csv">Spreadsheet (.csv)</option>
      <option value="maxqda">MAXQDA transcript (.txt)</option>
    </select>
    <button class="save-btn" id="saveBtn">💾 Download transcript</button>
    <a class="save-btn review-link" id="reviewLink" href="#">✏️ Review and edit with audio</a>

    <div class="result-label" style="display:block; margin-top:28px;">Recent transcripts</div>
    <div id="jobList" class="job-list"></div>
  </div>
</div>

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
    btnText.textContent = 'PROCESSING...';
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
      btnText.textContent = 'TRANSCRIBE';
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
    print("   Open your browser to: http://127.0.0.1:5000")
    if _PASSWORD_FROM_ENV:
        print("   Login password: set from APP_PASSWORD\n")
    else:
        print(f"   APP_PASSWORD not set. One-time password: {APP_PASSWORD}\n")
    jobs.resume_pending()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
