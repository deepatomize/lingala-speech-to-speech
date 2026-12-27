from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def normalize_audio_ffmpeg(
    input_path: str | Path,
    output_path: str | Path | None = None,
    sample_rate: int = 16000,
) -> Path:
    """Convertit n'importe quel audio en WAV mono 16 kHz PCM 16-bit via ffmpeg."""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Fichier audio introuvable : {src}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg n'est pas installé ou absent du PATH.")

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        dst = Path(tmp.name)
        tmp.close()
    else:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def load_wav_mono_float32(path: str | Path, expected_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Lit un WAV PCM 16-bit en tableau numpy float32 normalisé [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Profondeur WAV non supportée : {sampwidth * 8} bits")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if sr != expected_sr:
        raise ValueError(
            f"Fréquence {sr} Hz != {expected_sr} Hz. Normalisez d'abord via normalize_audio_ffmpeg()."
        )
    return data, sr


def write_wav_pcm16(path: str | Path, waveform: np.ndarray, sample_rate: int = 16000) -> Path:
    """Écrit un tableau numpy float32 [-1, 1] en WAV PCM 16-bit mono."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(waveform, dtype=np.float32).squeeze(), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return dst


def get_audio_duration_s(waveform: np.ndarray, sample_rate: int = 16000) -> float:
    if sample_rate <= 0:
        return 0.0
    return float(len(waveform)) / float(sample_rate)


def add_leading_silence(
    waveform: np.ndarray,
    pad_ms: int = 250,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Ajoute un léger silence en tête/queue pour éviter que le VAD ne coupe la 1re syllabe."""
    n_pad = int(sample_rate * pad_ms / 1000.0)
    if n_pad <= 0:
        return waveform
    zeros = np.zeros(n_pad, dtype=np.float32)
    return np.concatenate([zeros, np.asarray(waveform, dtype=np.float32).squeeze(), zeros])
