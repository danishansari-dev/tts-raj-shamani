"""Audio normalization, DC removal, and trailing-silence trimming utilities."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def remove_dc_and_rumble(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 55.0) -> np.ndarray:
    """Remove DC offset and sub-55 Hz mic rumble without altering vocal timbre."""
    if len(audio) < 64:
        return audio.astype(np.float32)
    centered = audio.astype(np.float64) - float(np.mean(audio))
    # 2nd-order Butterworth high-pass eliminates HVAC/desk bumps below fundamental speech pitch.
    sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, centered)
    return filtered.astype(np.float32)


def normalize_rms_and_peak(
    audio: np.ndarray,
    target_dbfs: float = -20.0,
    peak_limit_db: float = -1.0,
) -> np.ndarray:
    """Normalize speech segment RMS to target dBFS while strictly preventing digital clipping."""
    if len(audio) == 0:
        return audio.astype(np.float32)
    arr = audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms < 1e-7:
        return arr

    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    # Cap gain so quiet noise floors do not blow up excessively.
    gain = min(gain, 20.0)
    scaled = arr * gain

    peak_limit = 10.0 ** (peak_limit_db / 20.0)
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return scaled.astype(np.float32)


def trim_edge_silence(
    audio: np.ndarray,
    sample_rate: int,
    max_leading_silence_sec: float = 0.15,
    max_trailing_silence_sec: float = 0.35,
    threshold_db: float = -42.0,
) -> np.ndarray:
    """Trim excessive leading/trailing silence.

    VoxCPM2 fine-tuning requires trailing silence < 0.5s to prevent endless generation bugs.
    """
    if len(audio) == 0:
        return audio
    frame_len = max(1, int(0.02 * sample_rate))
    hop_len = max(1, int(0.01 * sample_rate))
    thresh_amp = 10.0 ** (threshold_db / 20.0)

    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    norm = audio / peak

    active_indices = []
    for start in range(0, max(1, len(norm) - frame_len + 1), hop_len):
        frame_rms = float(np.sqrt(np.mean(np.square(norm[start : start + frame_len]))))
        if frame_rms >= thresh_amp:
            active_indices.append(start)

    if not active_indices:
        return audio

    lead_pad = int(max_leading_silence_sec * sample_rate)
    trail_pad = int(max_trailing_silence_sec * sample_rate)
    start_idx = max(0, active_indices[0] - lead_pad)
    end_idx = min(len(audio), active_indices[-1] + frame_len + trail_pad)
    return audio[start_idx:end_idx]
