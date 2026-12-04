"""
Export a transcript to the formats agencies and QDA tools use.

All exporters take the transcript dict (as stored) plus job metadata and
return (bytes, mimetype, extension).
"""

import csv
import io
import os
import time
from typing import Dict, List, Tuple

DOCX_TEMPLATE = os.environ.get("DOCX_TEMPLATE")  # optional house-style .docx


def _speaker(t: dict, seg: dict) -> str:
    names = t.get("speaker_names") or {}
    return names.get(seg.get("speaker"), "") if seg.get("speaker") else ""


def _ts(seconds: float, sep: str = ",", hours: bool = True) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    base = f"{h:02d}:{m:02d}:{s:02d}" if hours else f"{h * 60 + m:02d}:{s:02d}"
    return f"{base}{sep}{ms:03d}"


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def turns(t: dict) -> List[Dict]:
    """Merge consecutive segments by the same speaker into turns."""
    out: List[Dict] = []
    for seg in t["segments"]:
        spk = _speaker(t, seg)
        if out and spk and out[-1]["speaker"] == spk:
            out[-1]["end"] = seg["end"]
            out[-1]["text"] += " " + seg["text"]
        else:
            out.append({"start": seg["start"], "end": seg["end"], "speaker": spk, "text": seg["text"]})
    return out


def to_txt(t: dict, meta: dict) -> bytes:
    lines = []
    for turn in turns(t):
        label = f"{turn['speaker']}: " if turn["speaker"] else ""
        lines.append(f"[{_hms(turn['start'])}] {label}{turn['text']}")
    return ("\n\n".join(lines) + "\n").encode("utf-8")


def to_srt(t: dict, meta: dict) -> bytes:
    blocks = []
    for i, seg in enumerate(t["segments"], 1):
        spk = _speaker(t, seg)
        text = f"{spk}: {seg['text']}" if spk else seg["text"]
        blocks.append(f"{i}\n{_ts(seg['start'])} --> {_ts(seg['end'])}\n{text}\n")
    return "\n".join(blocks).encode("utf-8")


def to_vtt(t: dict, meta: dict) -> bytes:
    blocks = ["WEBVTT\n"]
    for seg in t["segments"]:
        spk = _speaker(t, seg)
        # WebVTT voice tags carry the speaker name
        text = f"<v {spk}>{seg['text']}" if spk else seg["text"]
        blocks.append(f"{_ts(seg['start'], '.')} --> {_ts(seg['end'], '.')}\n{text}\n")
    return "\n".join(blocks).encode("utf-8")


def to_csv(t: dict, meta: dict) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["segment", "start", "end", "start_seconds", "end_seconds", "speaker", "text",
                "flags", "edited"])
    for seg in t["segments"]:
        w.writerow([seg["id"], _hms(seg["start"]), _hms(seg["end"]), seg["start"], seg["end"],
                    _speaker(t, seg), seg["text"], ";".join(seg.get("flags", [])),
                    "yes" if seg.get("edited") else "no"])
    # BOM so Excel opens UTF-8 correctly
    return ("﻿" + buf.getvalue()).encode("utf-8")


def to_maxqda(t: dict, meta: dict) -> bytes:
    """MAXQDA transcript import: '#hh:mm:ss-d#' timestamps and 'Speaker: text' lines."""
    lines = []
    for turn in turns(t):
        s = turn["start"]
        stamp = f"#{_hms(s)}-{int((s % 1) * 10)}#"
        label = f"{turn['speaker']}: " if turn["speaker"] else ""
        lines.append(f"{label}{turn['text']} {stamp}")
    return ("\n\n".join(lines) + "\n").encode("utf-8")


def to_docx(t: dict, meta: dict) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document(DOCX_TEMPLATE) if DOCX_TEMPLATE else Document()
    reviewed = meta.get("reviewed")

    header = doc.sections[0].header.paragraphs[0]
    header.text = ("Reviewed transcript" if reviewed
                   else "AI DRAFT – UNVERIFIED. Check against the recording before use.")

    doc.add_heading(meta.get("project") or "Transcript", level=1)
    rows = [
        ("Recording", meta.get("filename", "")),
        ("Project", meta.get("project", "")),
        ("Duration", _hms(t.get("duration", 0))),
        ("Language", t.get("language", "")),
        ("Speech engine", f"Whisper {t.get('model', '')} (faster-whisper), run locally"),
        ("Status", "Reviewed by a person" if reviewed else "AI draft, not yet reviewed"),
        ("Exported", time.strftime("%d %B %Y %H:%M")),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for k, v in rows:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = k, str(v)
        cells[0].paragraphs[0].runs[0].bold = True

    names = t.get("speaker_names") or {}
    if names:
        doc.add_paragraph()
        doc.add_paragraph("Speakers: " + ", ".join(names.values()))

    doc.add_paragraph()
    for turn in turns(t):
        p = doc.add_paragraph()
        stamp = p.add_run(f"[{_hms(turn['start'])}] ")
        stamp.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
        stamp.font.size = Pt(9)
        if turn["speaker"]:
            p.add_run(f"{turn['speaker']}: ").bold = True
        p.add_run(turn["text"])

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


FORMATS: Dict[str, Tuple] = {
    "txt": (to_txt, "text/plain; charset=utf-8", "txt"),
    "docx": (to_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
    "srt": (to_srt, "application/x-subrip; charset=utf-8", "srt"),
    "vtt": (to_vtt, "text/vtt; charset=utf-8", "vtt"),
    "csv": (to_csv, "text/csv; charset=utf-8", "csv"),
    "maxqda": (to_maxqda, "text/plain; charset=utf-8", "maxqda.txt"),
}


def export(fmt: str, t: dict, meta: dict) -> Tuple[bytes, str, str]:
    fn, mime, ext = FORMATS[fmt]
    return fn(t, meta), mime, ext
