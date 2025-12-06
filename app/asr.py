# app/asr.py

from typing import Dict, Any

import numpy as np
import soundfile as sf
import librosa

from .config import WHISPER_MODEL_NAME


def _load_audio_no_ffmpeg(path: str, target_sr: int = 16000) -> np.ndarray:
    """
    Load an audio file WITHOUT using ffmpeg, using soundfile + librosa.

    Returns a mono float32 numpy array at `target_sr` sampling rate.
    """
    # Read with soundfile
    audio, sr = sf.read(path)

    # If stereo, convert to mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Ensure float32
    audio = audio.astype(np.float32)

    return audio


def transcribe_audio_local(wav_path: str) -> Dict[str, Any]:
    """
    Transcribe a WAV file using local Whisper, without ffmpeg.

    - Expects a valid WAV file at `wav_path`
    - Uses `openai-whisper` (pip install openai-whisper)
    - Returns a dict containing at least: {"text": "...", "segments": [...]}
      (segments may be empty if you don't need them)

    Raises a RuntimeError with a clear message if whisper is not installed.
    """
    try:
        import whisper
    except ImportError as e:
        raise RuntimeError(
            "Local Whisper is not installed. Install it with: "
            "`pip install openai-whisper`"
        ) from e

    # Load audio as numpy array (no ffmpeg)
    audio = _load_audio_no_ffmpeg(wav_path, target_sr=16000)

    # Load the Whisper model (e.g. tiny / base / small / medium / large)
    model = whisper.load_model(WHISPER_MODEL_NAME)

    # Transcribe from numpy array
    # Passing `audio=` avoids whisper.load_audio() which uses ffmpeg internally.
    result = model.transcribe(audio=audio, fp16=False)

    # result already has 'text' and 'segments'
    # Just return it directly so the rest of your pipeline still works.
    return result
