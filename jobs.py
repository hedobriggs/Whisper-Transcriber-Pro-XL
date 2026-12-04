"""
Background transcription jobs.

Uploads are queued and processed one at a time by a worker thread, so a
90-minute focus group does not have to finish inside one web request.
"""

import os
import queue
import threading
import traceback

import audio
import diarize
import engine
import store

_queue: "queue.Queue[str]" = queue.Queue()
_worker = None
_worker_lock = threading.Lock()


def submit(job_id: str):
    _queue.put(job_id)
    start_worker()


def start_worker():
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, name="transcribe-worker", daemon=True)
            _worker.start()


def resume_pending():
    for job_id in store.requeue_interrupted():
        submit(job_id)


def _run():
    while True:
        job_id = _queue.get()
        try:
            process(job_id)
        finally:
            _queue.task_done()


def process(job_id: str):
    job = store.get_job(job_id, full=False)
    if not job or job["status"] != "queued":
        return
    opts = job["options"]
    speakers = opts.get("speakers", "off")
    asr_share = 0.8 if speakers != "off" else 1.0
    store.update_job(job_id, status="running", progress=0.0)
    temp_files = []
    try:
        media = job["media_path"]
        audio_path = media
        if opts.get("enhance", True):
            audio_path = audio.enhance_audio(media)
            temp_files.append(audio_path)

        def progress(frac):
            store.update_job(job_id, progress=round(frac * asr_share, 3))

        transcript = engine.transcribe(audio_path, profile=opts.get("model", "base"),
                                       on_progress=progress)
        if speakers != "off":
            # diarize the original audio: noise reduction can blur voices together
            wav = audio.to_wav(media)
            temp_files.append(wav)
            diarize.diarize(wav, transcript, template=speakers,
                            num_speakers=opts.get("num_speakers"))
            text = diarize.format_by_speaker(transcript)
        else:
            text = engine.format_with_paragraphs(transcript.segments)
        draft = transcript.to_dict()
        store.update_job(job_id, status="done", progress=1.0, text=text, transcript=draft)
        store.log("transcribed", job_id, "system", store.sha256_json(draft), {
            "engine": "faster-whisper", "model": draft["model"], "language": draft["language"],
            "speakers": speakers, "enhance": bool(opts.get("enhance", True)),
            "segments": len(draft["segments"]),
            "flagged": sum(1 for seg in draft["segments"] if seg["flags"])})
    except Exception as e:  # keep the worker alive
        traceback.print_exc()
        store.update_job(job_id, status="failed", error=str(e))
        store.log("failed", job_id, "system", details={"error": str(e)})
    finally:
        for path in temp_files:
            if os.path.exists(path):
                os.remove(path)
