#!/usr/bin/env python3
"""
Local Whisper Transcription — Web App (v2)
A Flask server providing a browser-based UI for transcribing audio/video
files locally using Whisper — now with noise reduction and voice
enhancement applied before transcription for improved accuracy.

Run with:
    python3 app.py

Then open:
    http://127.0.0.1:5000
"""

import os
import tempfile

import numpy as np
import noisereduce as nr
import soundfile as sf
from pydub import AudioSegment
from flask import Flask, request, jsonify, render_template_string

import torch

# --- Patch torch.load so Whisper's checkpoint loading works on this torch version ---
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

import whisper

app = Flask(__name__)
from prometheus_flask_exporter import PrometheusMetrics
metrics = PrometheusMetrics(app)

# Cache loaded models so we don't reload from disk on every request
_loaded_models = {}


def get_model(model_name: str):
    if model_name not in _loaded_models:
        print(f"Loading Whisper model: {model_name} ...")
        _loaded_models[model_name] = whisper.load_model(model_name, device="cpu")
    return _loaded_models[model_name]


def enhance_audio(input_path: str) -> str:
    """
    Cleans up the audio before transcription:
      1. Converts to mono WAV (Whisper's preferred format)
      2. Normalizes volume (fixes quiet/inconsistent recordings)
      3. Reduces background noise (hiss, hum, static)
    Returns the path to a new, enhanced temp WAV file.
    """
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


def format_with_paragraphs(segments, pause_threshold: float = 2.0) -> str:
    """
    Groups Whisper's segments into paragraphs based on natural pauses,
    so the output reads like a real transcript instead of one long block.
    """
    if not segments:
        return ""

    paragraphs = []
    current_paragraph = [segments[0]["text"].strip()]

    for i in range(1, len(segments)):
        gap = segments[i]["start"] - segments[i - 1]["end"]
        if gap > pause_threshold:
            paragraphs.append(" ".join(current_paragraph))
            current_paragraph = [segments[i]["text"].strip()]
        else:
            current_paragraph.append(segments[i]["text"].strip())

    paragraphs.append(" ".join(current_paragraph))
    return "\n\n".join(paragraphs)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Whisper Transcriber</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
    color: #eee;
  }
  .card {
    background: #0f172a;
    border: 1px solid #253356;
    border-radius: 16px;
    padding: 32px;
    width: 100%;
    max-width: 620px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.4);
  }
  h1 {
    font-size: 22px;
    margin: 0 0 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  p.subtitle {
    color: #8b93a7;
    margin: 0 0 24px;
    font-size: 14px;
  }
  .dropzone {
    border: 2px dashed #3b4a73;
    border-radius: 12px;
    padding: 36px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s ease;
    background: #131c33;
  }
  .dropzone.dragover {
    border-color: #6c5ce7;
    background: #1a2340;
  }
  .dropzone .icon { font-size: 34px; margin-bottom: 8px; }
  .dropzone .main-text { font-weight: 600; font-size: 15px; }
  .dropzone .sub-text { color: #7280a0; font-size: 13px; margin-top: 4px; }
  #fileInput { display: none; }
  .file-picked {
    margin-top: 14px;
    background: #1a2340;
    border: 1px solid #3b4a73;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    display: none;
    align-items: center;
    justify-content: space-between;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 20px;
  }
  select {
    flex: 1;
    background: #131c33;
    color: #eee;
    border: 1px solid #3b4a73;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 14px;
  }
  .toggle-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 16px;
    background: #131c33;
    border: 1px solid #3b4a73;
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 13px;
  }
  .toggle-row .label-text { display: flex; flex-direction: column; }
  .toggle-row .label-text small { color: #7280a0; margin-top: 2px; }
  .switch {
    position: relative;
    width: 42px;
    height: 24px;
    flex-shrink: 0;
    margin-left: 12px;
  }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute;
    cursor: pointer;
    top: 0; left: 0; right: 0; bottom: 0;
    background-color: #3b4a73;
    transition: 0.2s;
    border-radius: 24px;
  }
  .slider:before {
    position: absolute;
    content: "";
    height: 18px;
    width: 18px;
    left: 3px;
    bottom: 3px;
    background-color: white;
    transition: 0.2s;
    border-radius: 50%;
  }
  input:checked + .slider { background-color: #6c5ce7; }
  input:checked + .slider:before { transform: translateX(18px); }
  button.transcribe-btn {
    width: 100%;
    margin-top: 18px;
    background: linear-gradient(135deg, #6c5ce7, #0984e3);
    color: white;
    border: none;
    padding: 14px;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    transition: opacity 0.2s;
  }
  button.transcribe-btn:disabled { opacity: 0.6; cursor: not-allowed; }
  .spinner {
    width: 16px;
    height: 16px;
    border: 2px solid rgba(255,255,255,0.4);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    display: none;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .result-box {
    margin-top: 22px;
    background: #131c33;
    border: 1px solid #253356;
    border-radius: 10px;
    padding: 16px;
    min-height: 90px;
    font-size: 14px;
    line-height: 1.6;
    white-space: pre-wrap;
    display: none;
  }
  .result-label {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #7280a0;
    margin-bottom: 10px;
    display: none;
  }
  .save-btn {
    margin-top: 14px;
    width: 100%;
    background: #1a2340;
    color: #eee;
    border: 1px solid #3b4a73;
    padding: 12px;
    border-radius: 8px;
    font-size: 14px;
    cursor: pointer;
    display: none;
  }
  .save-btn:hover { background: #202a4a; }
  .status-text {
    text-align: center;
    font-size: 13px;
    color: #7280a0;
    margin-top: 10px;
    display: none;
  }
  .error-text {
    text-align: center;
    font-size: 13px;
    color: #ff6b6b;
    margin-top: 10px;
    display: none;
  }
</style>
</head>
<body>

<div class="card">
  <h1>🎙️ Whisper Transcriber</h1>
  <p class="subtitle">Drop an audio or video file. Transcribed entirely on your Mac — nothing leaves your device.</p>

  <div class="dropzone" id="dropzone">
    <div class="icon">📁</div>
    <div class="main-text">Drag & drop a file here</div>
    <div class="sub-text">or click to browse — MP3, WAV, MP4, M4A supported</div>
    <input type="file" id="fileInput" accept="audio/*,video/*">
  </div>

  <div class="file-picked" id="filePicked">
    <span id="fileName"></span>
    <span id="clearFile" style="cursor:pointer; color:#ff6b6b;">✕</span>
  </div>

  <div class="controls">
    <select id="modelSelect">
      <option value="base">Base (fast, good accuracy)</option>
      <option value="small">Small (slower, better accuracy)</option>
      <option value="tiny">Tiny (fastest, lowest accuracy)</option>
    </select>
  </div>

  <div class="toggle-row">
    <div class="label-text">
      <span>🔊 Enhance Audio</span>
      <small>Reduces background noise & normalizes volume before transcribing</small>
    </div>
    <label class="switch">
      <input type="checkbox" id="enhanceToggle" checked>
      <span class="slider"></span>
    </label>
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

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });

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
    if (!selectedFile) {
      showError('Please select an audio or video file first.');
      return;
    }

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

    try {
      const response = await fetch('/transcribe', {
        method: 'POST',
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || 'Something went wrong.');
      }

      lastTranscript = data.text;
      resultBox.textContent = data.text;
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


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    uploaded_file = request.files["file"]
    model_name = request.form.get("model", "base")
    enhance = request.form.get("enhance", "true") == "true"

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

        model = get_model(model_name)
        result = model.transcribe(audio_path)
        text = format_with_paragraphs(result["segments"])

        return jsonify({"text": text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if enhanced_path and os.path.exists(enhanced_path):
            os.remove(enhanced_path)


if __name__ == "__main__":
    print("\n🚀 Starting Whisper Transcriber...")
    print("   Open your browser to: http://127.0.0.1:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
