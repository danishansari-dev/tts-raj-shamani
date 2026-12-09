"""Unit tests for audio normalization, edge silence trimming, and quality filtering."""

from __future__ import annotations

import numpy as np

from src.audio_processing.normalize import normalize_rms_and_peak, remove_dc_and_rumble, trim_edge_silence
from src.audio_processing.quality_filter import assess_segment_quality


def test_trim_edge_silence_keeps_trailing_under_500ms():
    sr = 16000
    silence = np.zeros(int(1.5 * sr), dtype=np.float32)
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    speech = 0.2 * np.sin(2 * np.pi * 220 * t)
    audio = np.concatenate([silence, speech, silence])
    trimmed = trim_edge_silence(audio, sr, max_leading_silence_sec=0.1, max_trailing_silence_sec=0.3)
    # Original was 5.0s; trimmed should be ~2.4s (speech + <=0.4s total edge pads).
    assert 2.0 <= len(trimmed) / sr <= 2.6


def test_quality_filter_rejects_clipping_and_constant_noise_bed():
    sr = 16000
    t = np.linspace(0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
    # Heavily clipped square-like wave
    clipped = np.clip(5.0 * np.sin(2 * np.pi * 180 * t), -1.0, 1.0)
    qa_clip = assess_segment_quality(clipped, sr)
    assert not qa_clip.passed
    assert "clipping" in qa_clip.rejection_reason

    # Constant broadband white noise (flat spectrum + zero pause gap -> low SNR / music bed)
    rng = np.random.default_rng(42)
    noise = 0.08 * rng.standard_normal(4 * sr).astype(np.float32)
    qa_noise = assess_segment_quality(noise, sr)
    assert not qa_noise.passed


def test_clean_modulated_speech_passes_quality_filter():
    sr = 16000
    t = np.linspace(0, 4.5, int(4.5 * sr), endpoint=False, dtype=np.float32)
    # Amplitude-modulated speech-like bursts separated by clean quiet pauses.
    envelope = np.where((t % 1.1) < 0.75, 1.0, 0.002).astype(np.float32)
    harmonic = (0.25 * np.sin(2 * np.pi * 140 * t) + 0.12 * np.sin(2 * np.pi * 280 * t)).astype(np.float32)
    synthetic_speech = normalize_rms_and_peak(remove_dc_and_rumble(envelope * harmonic, sr))
    qa = assess_segment_quality(synthetic_speech, sr)
    assert qa.passed, f"Expected clean speech to pass, got {qa}"
