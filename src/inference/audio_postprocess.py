"""Stitching, pause control, crossfading, speed scaling, normalization, and WAV/MP3 export."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import soxr

from src.audio_processing.normalize import normalize_rms_and_peak, trim_edge_silence


def apply_edge_fade(audio: np.ndarray, sample_rate: int, fade_ms: int = 12) -> np.ndarray:
    """Apply short raised-cosine fade-in/out to prevent clicks at join boundaries."""
    fade_samples = min(len(audio) // 4, int(sample_rate * fade_ms / 1000.0))
    if fade_samples < 4:
        return audio.astype(np.float32)
    out = audio.astype(np.float32).copy()
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_samples, dtype=np.float32) / fade_samples))
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def adjust_speed_ffmpeg(audio: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Pitch-preserving speaking speed adjustment via FFmpeg atempo filter."""
    if abs(speed - 1.0) < 0.01:
        return audio
    clamped = max(0.5, min(2.0, float(speed)))
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-filter:a",
            f"atempo={clamped:.4f}",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=audio.astype(np.float32).tobytes(),
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return audio
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def stitch_chunks_with_pauses(
    chunks: List[Tuple[np.ndarray, bool]],
    sample_rate: int,
    sentence_pause_ms: int = 280,
    paragraph_pause_ms: int = 650,
    crossfade_ms: int = 20,
    target_dbfs: float = -18.0,
    peak_limit_db: float = -1.0,
) -> np.ndarray:
    """Clean, crossfade, insert calibrated pauses, and master-normalize synthesized chunks."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    sent_gap = np.zeros(int(sample_rate * sentence_pause_ms / 1000.0), dtype=np.float32)
    para_gap = np.zeros(int(sample_rate * paragraph_pause_ms / 1000.0), dtype=np.float32)
    xfade = int(sample_rate * crossfade_ms / 1000.0)

    parts: List[np.ndarray] = []
    for idx, (raw, is_para_end) in enumerate(chunks):
        trimmed = trim_edge_silence(raw, sample_rate, max_leading_silence_sec=0.06, max_trailing_silence_sec=0.12)
        faded = apply_edge_fade(trimmed, sample_rate, fade_ms=12)

        if not parts:
            parts.append(faded)
        else:
            # When previous piece is silence gap, append directly; otherwise apply short crossfade.
            if xfade > 0 and len(parts[-1]) > xfade and len(faded) > xfade and np.max(np.abs(parts[-1][-xfade:])) > 1e-4:
                prev = parts[-1]
                fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
                fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                blended = prev[-xfade:] * fade_out + faded[:xfade] * fade_in
                parts[-1] = prev[:-xfade]
                parts.append(blended)
                parts.append(faded[xfade:])
            else:
                parts.append(faded)

        if idx < len(chunks) - 1:
            parts.append(para_gap if is_para_end else sent_gap)

    joined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return normalize_rms_and_peak(joined, target_dbfs=target_dbfs, peak_limit_db=peak_limit_db)


def export_audio_file(
    audio: np.ndarray,
    orig_sr: int,
    out_path: Path,
    target_sr: int = 48000,
    mp3_bitrate: str = "192k",
) -> Path:
    """Resample if requested and export audio cleanly to WAV or MP3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_data = audio.astype(np.float32)
    if target_sr != orig_sr and len(wav_data) > 0:
        wav_data = soxr.resample(wav_data, orig_sr, target_sr).astype(np.float32)

    ext = out_path.suffix.lower()
    if ext == ".wav":
        sf.write(str(out_path), wav_data, target_sr, subtype="PCM_16")
        return out_path

    if ext == ".mp3":
        tmp_wav = out_path.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), wav_data, target_sr, subtype="PCM_16")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                mp3_bitrate,
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        tmp_wav.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg MP3 export failed: {proc.stderr.strip()}")
        return out_path

    raise ValueError(f"Unsupported audio export extension: {ext}")
