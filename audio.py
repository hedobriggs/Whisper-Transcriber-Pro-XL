"""Audio helpers: decoding and optional clean-up before transcription."""

import os
import tempfile

import noisereduce as nr
import soundfile as sf
from pydub import AudioSegment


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
