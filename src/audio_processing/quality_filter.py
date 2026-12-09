"""Acoustic quality, clipping, SNR, and background-music rejection filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import librosa
import librosa.core.audio
import librosa.decompose
import librosa.feature
import numpy as np
import soxr


@dataclass
class QualityAssessment:
    """Detailed acoustic inspection result for a candidate speech clip."""

    passed: bool
    quality_tier: str
    rejection_reason: str
    metrics: Dict[str, float]


def assess_segment_quality(
    audio: np.ndarray,
    sample_rate: int,
    min_duration_sec: float = 3.0,
    max_duration_sec: float = 25.0,
    min_snr_db: float = 15.0,
    max_music_ratio: float = 0.35,
    clipping_threshold: float = 0.99,
    max_clipping_ratio: float = 0.005,
) -> QualityAssessment:
    """Evaluate a speech clip for distortion, noise floor, background music, and duration."""
    dur = len(audio) / float(sample_rate)
    if dur < min_duration_sec:
        return QualityAssessment(False, "rejected", f"duration_too_short:{dur:.2f}s", {"duration_sec": dur})
    if dur > max_duration_sec:
        return QualityAssessment(False, "rejected", f"duration_too_long:{dur:.2f}s", {"duration_sec": dur})

    arr = audio.astype(np.float32)
    clip_ratio = float(np.mean(np.abs(arr) >= clipping_threshold))
    if clip_ratio > max_clipping_ratio:
        return QualityAssessment(
            False,
            "rejected",
            f"heavy_clipping:{clip_ratio:.4f}",
            {"duration_sec": dur, "clip_ratio": clip_ratio},
        )

    # Downsample to 16 kHz for consistent frame-level SNR and spectral analysis.
    if sample_rate != 16000:
        arr_16k = soxr.resample(arr, sample_rate, 16000)
    else:
        arr_16k = arr

    frame_rms = librosa.feature.rms(y=arr_16k, frame_length=400, hop_length=160)[0]
    if len(frame_rms) < 10:
        return QualityAssessment(False, "rejected", "too_few_frames", {"duration_sec": dur})

    # Estimate speech energy (85th percentile) vs pause/background floor (10th percentile).
    # Continuous background music raises the 10th percentile floor, reducing apparent SNR.
    speech_rms = float(np.percentile(frame_rms, 85))
    noise_rms = float(np.percentile(frame_rms, 10)) + 1e-7
    snr_db = float(20.0 * np.log10(max(speech_rms, 1e-7) / noise_rms))

    # Measure spectral flatness and pause-bed harmonicity to detect background music beds.
    quiet_mask = frame_rms < np.percentile(frame_rms, 25)
    flatness = librosa.feature.spectral_flatness(y=arr_16k, n_fft=512, hop_length=160)[0]
    mean_flatness = float(np.mean(flatness))

    # High energy in quietest frames relative to active speech indicates steady background music/noise.
    pause_to_speech_ratio = float(np.mean(frame_rms[quiet_mask]) / max(speech_rms, 1e-7)) if np.any(quiet_mask) else 0.0

    # Measure rhythmic/percussive transient density via fast STFT spectral flux (avoids slow CPU HPSS).
    stft_mag = np.abs(librosa.stft(arr_16k, n_fft=512, hop_length=160))
    flux = np.sqrt(np.mean(np.square(np.maximum(0.0, np.diff(stft_mag, axis=1))), axis=0))
    perc_ratio = float(np.mean(flux) / (np.mean(stft_mag) + 1e-9))
    perc_norm = min(1.0, perc_ratio / 2.5)

    # Music score combines pause bed elevation and excessive rhythmic/percussive bed.
    music_bed_score = min(1.0, 0.75 * pause_to_speech_ratio + 0.25 * perc_norm)

    metrics = {
        "duration_sec": round(dur, 3),
        "snr_db": round(snr_db, 2),
        "clip_ratio": round(clip_ratio, 6),
        "pause_to_speech_ratio": round(pause_to_speech_ratio, 4),
        "spectral_flatness": round(mean_flatness, 4),
        "music_bed_score": round(music_bed_score, 4),
    }

    if snr_db < min_snr_db:
        return QualityAssessment(False, "rejected", f"low_snr:{snr_db:.1f}dB", metrics)
    if music_bed_score > max_music_ratio or pause_to_speech_ratio > 0.35:
        return QualityAssessment(
            False,
            "rejected",
            f"background_music_or_bed:score={music_bed_score:.2f}",
            metrics,
        )
    if mean_flatness > 0.30:
        return QualityAssessment(False, "rejected", f"high_noise_flatness:{mean_flatness:.2f}", metrics)

    tier = "high" if snr_db >= 24.0 and music_bed_score < 0.18 else "medium"
    return QualityAssessment(True, tier, "", metrics)
