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

import hmac
import os
import secrets
import tempfile
from functools import wraps

import noisereduce as nr
import soundfile as sf
from pydub import AudioSegment
from flask import Flask, request, jsonify, render_template_string, session, redirect, url_for

import diarize
import engine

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

def to_wav(input_path: str) -> str:
    """Decode any audio/video file to 16 kHz mono WAV."""
    audio = AudioSegment.from_file(input_path).set_channels(1).set_frame_rate(16000)
    wav_path = tempfile.NamedTemporaryFile(delete=False, suffix="_16k.wav").name
    audio.export(wav_path, format="wav")
    return wav_path


def enhance_audio(input_path: str) -> str:
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1)

    change_in_dbfs = -20.0 - audio.dBFS
    audio = audio.apply_gain(change_in_dbfs)

    raw_wav_path = tempfile.NamedTemporaryFile(delete=False, suffix="_raw.wav").name
    audio.export(raw_wav_path, format="wav")

    data, samplerate = sf.read(raw_wav_path)
    reduced = nr.reduce_noise(y=data, sr=samplerate, stationary=False)

    enhanced_path = tempfile.NamedTemporaryFile(delete=False, suffix="_enhanced.wav").name
    sf.write(enhanced_path, reduced, samplerate)

    os.remove(raw_wav_path)
    return enhanced_path


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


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
        <label>Password</label>
        <input type="password" name="password" placeholder="Enter access password" autofocus required>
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
  select {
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
  select:focus { border-color: #6c5ce7; }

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
  }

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
  <a href="/logout" class="logout-link">Sign Out</a>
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

    <button class="save-btn" id="saveBtn">💾 Save Transcript (.txt)</button>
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

    transcribeBtn.disabled = true;
    spinner.style.display = 'inline-block';
    btnText.textContent = 'PROCESSING...';
    statusText.style.display = 'block';

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('model', modelSelect.value);
    formData.append('enhance', enhanceToggle.checked ? 'true' : 'false');
    formData.append('speakers', document.getElementById('speakerSelect').value);
    formData.append('num_speakers', document.getElementById('numSpeakers').value);

    try {
      const response = await fetch('/transcribe', { method: 'POST', body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Something went wrong.');

      lastTranscript = data.text;
      resultBox.textContent = data.text;
      if (data.flagged) {
        showError(data.flagged + ' passage(s) flagged for review (low confidence or possible invented text).');
      }
      resultBox.style.display = 'block';
      resultLabel.style.display = 'block';
      saveBtn.style.display = 'block';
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
    const blob = new Blob([lastTranscript], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const baseName = selectedFile ? selectedFile.name.replace(/\\.[^/.]+$/, '') : 'transcript';
    a.href = url;
    a.download = baseName + '.txt';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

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
    error = None
    if request.method == "POST":
        entered_password = request.form.get("password", "")
        if hmac.compare_digest(entered_password.encode(), APP_PASSWORD.encode()):
            session["logged_in"] = True
            return redirect(url_for("index"))
        error = "Incorrect password. Try again."
    return render_template_string(LOGIN_PAGE, error=error)


@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template_string(HTML_PAGE)


@app.route("/transcribe", methods=["POST"])
@login_required
def transcribe():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    uploaded_file = request.files["file"]
    model_name = request.form.get("model", "base")
    if model_name not in ALLOWED_MODELS:
        return jsonify({"error": "Unknown model."}), 400
    enhance = request.form.get("enhance", "true") == "true"
    speakers = request.form.get("speakers", "off")
    if speakers != "off" and speakers not in diarize.ROLE_TEMPLATES:
        return jsonify({"error": "Unknown speaker option."}), 400
    if speakers != "off" and not diarize.available():
        return jsonify({"error": "Speaker labels need pyannote: pip install -r requirements-diarization.txt"}), 400
    try:
        num_speakers = int(request.form.get("num_speakers") or 0) or None
    except ValueError:
        return jsonify({"error": "Number of speakers must be a whole number."}), 400

    if uploaded_file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    suffix = os.path.splitext(uploaded_file.filename)[1] or ".tmp"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        uploaded_file.save(tmp.name)
        tmp_path = tmp.name

    enhanced_path = None

    try:
        audio_path = tmp_path
        if enhance:
            enhanced_path = enhance_audio(tmp_path)
            audio_path = enhanced_path

        transcript = engine.transcribe(audio_path, profile=model_name)
        if speakers != "off":
            # diarize the original audio: noise reduction can blur voices together
            wav_path = to_wav(tmp_path)
            try:
                diarize.diarize(wav_path, transcript, template=speakers, num_speakers=num_speakers)
            finally:
                os.remove(wav_path)
            text = diarize.format_by_speaker(transcript)
        else:
            text = engine.format_with_paragraphs(transcript.segments)
        flagged = sum(1 for seg in transcript.segments if seg.flags)

        return jsonify({"text": text, "flagged": flagged, "transcript": transcript.to_dict()})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if enhanced_path and os.path.exists(enhanced_path):
            os.remove(enhanced_path)


if __name__ == "__main__":
    print("\n🚀 Starting Whisper Transcriber Pro XL...")
    print("   Open your browser to: http://127.0.0.1:5000")
    if _PASSWORD_FROM_ENV:
        print("   Login password: set from APP_PASSWORD\n")
    else:
        print(f"   APP_PASSWORD not set. One-time password: {APP_PASSWORD}\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
