# app/audio_features.py
from typing import Dict, List, Tuple
import numpy as np
import librosa
from pydub import AudioSegment
import parselmouth

def convert_to_wav(file_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """
    Convert arbitrary audio bytes to mono 16kHz WAV bytes using pydub.
    """
    audio = AudioSegment.from_file(io.BytesIO(file_bytes))
    audio = audio.set_frame_rate(sample_rate).set_channels(1).set_sample_width(2)
    out_buf = io.BytesIO()
    audio.export(out_buf, format="wav")
    return out_buf.getvalue()

def load_audio_from_path(wav_path: str):
    y, sr = librosa.load(wav_path, sr=None)
    return y, sr

def detect_silences(y, sr, frame_length=2048, hop_length=512, top_db=30) -> List[Tuple[float, float]]:
    """
    Return list of (start_sec, end_sec) intervals that are silent.
    librosa.effects.split returns non-silent intervals; we invert that.
    """
    intervals = librosa.effects.split(
        y, top_db=top_db, frame_length=frame_length, hop_length=hop_length
    )
    duration = librosa.get_duration(y=y, sr=sr)

    silent_intervals: List[Tuple[float, float]] = []
    prev_end = 0.0
    for start, end in intervals:
        s_sec = start / sr
        e_sec = end / sr
        if s_sec > prev_end:
            silent_intervals.append((prev_end, s_sec))
        prev_end = e_sec
    if prev_end < duration:
        silent_intervals.append((prev_end, duration))
    return silent_intervals

def compute_audio_features(wav_path: str) -> Dict[str, float]:
    """
    Compute basic acoustic features for delivery scoring.
    """
    y, sr = load_audio_from_path(wav_path)
    duration = librosa.get_duration(y=y, sr=sr)

    # Energy / loudness
    rms = float(librosa.feature.rms(y=y).mean())
    energy_var = float(np.var(librosa.feature.rms(y=y)))

    # Pitch using Praat via parselmouth
    snd = parselmouth.Sound(wav_path)
    pitch = snd.to_pitch()
    pitch_values = pitch.selected_array["frequency"]
    pitch_values = pitch_values[pitch_values != 0]
    mean_pitch = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 0.0
    pitch_var = float(np.var(pitch_values)) if len(pitch_values) > 0 else 0.0

    # Speaking rate proxy using onset rate
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    onsets_per_sec = len(onsets) / max(duration, 1e-6)

    # Silence statistics
    silent_intervals = detect_silences(y, sr)
    total_silence = sum(end - start for (start, end) in silent_intervals)
    pause_ratio = total_silence / max(duration, 1e-6)

    return {
        "duration": duration,
        "rms": rms,
        "energy_var": energy_var,
        "mean_pitch": mean_pitch,
        "pitch_var": pitch_var,
        "onsets_per_sec": onsets_per_sec,
        "pause_ratio": pause_ratio,
        "num_pauses": float(len(silent_intervals)),
    }

def estimate_emotion_heuristic(features: Dict[str, float]) -> Dict[str, float]:
    """
    Heuristic emotional/behavioral signals:
    - enthusiasm ~ pitch variability * loudness
    - nervousness ~ pause_ratio
    - confidence ~ high loudness and low nervousness
    """
    mean_pitch = features.get("mean_pitch", 0.0)
    pitch_var = features.get("pitch_var", 0.0)
    rms = features.get("rms", 0.0)
    pause_ratio = features.get("pause_ratio", 0.0)

    enthusiasm = min(max((pitch_var / (mean_pitch + 1e-6)) * (rms + 1e-6) * 10, 0), 1.0)
    nervousness = min(max(pause_ratio * 2.0, 0), 1.0)
    confidence = min(max(1.0 - nervousness + (rms * 0.5), 0), 1.0)

    return {
        "enthusiasm": float(enthusiasm),
        "nervousness": float(nervousness),
        "confidence": float(confidence),
    }
