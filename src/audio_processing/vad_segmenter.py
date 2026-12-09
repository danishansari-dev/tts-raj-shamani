"""Silero VAD speech segmentation tailored for neural TTS training clip durations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad


@dataclass
class SpeechSpan:
    """Represents a speech segment interval in seconds."""

    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


class SileroSegmenter:
    """Wraps Silero VAD to extract sentence/phrase-aligned clips in [min_sec, max_sec]."""

    def __init__(
        self,
        min_segment_sec: float = 3.0,
        max_segment_sec: float = 20.0,
        min_silence_ms: int = 350,
        speech_pad_ms: int = 120,
        threshold: float = 0.5,
    ) -> None:
        self.min_segment_sec = min_segment_sec
        self.max_segment_sec = max_segment_sec
        self.min_silence_ms = min_silence_ms
        self.speech_pad_ms = speech_pad_ms
        self.threshold = threshold
        # Prefer ONNX backend when available: 5-10x faster and dramatically lower RAM on CPU.
        try:
            self._model = load_silero_vad(onnx=True)
        except Exception:
            self._model = load_silero_vad(onnx=False)

    def detect_raw_spans(self, audio_16k: np.ndarray) -> List[SpeechSpan]:
        """Run Silero VAD on 16 kHz mono float32 waveform and return speech spans in seconds."""
        tensor = torch.from_numpy(audio_16k.astype(np.float32))
        timestamps = get_speech_timestamps(
            tensor,
            self._model,
            sampling_rate=16000,
            threshold=self.threshold,
            min_speech_duration_ms=500,
            min_silence_duration_ms=self.min_silence_ms,
            speech_pad_ms=self.speech_pad_ms,
        )
        return [
            SpeechSpan(start_sec=ts["start"] / 16000.0, end_sec=ts["end"] / 16000.0)
            for ts in timestamps
        ]

    def _split_long_span(self, span: SpeechSpan, audio_16k: np.ndarray) -> List[SpeechSpan]:
        """Split a continuous >max_segment_sec span at lowest-energy local minima."""
        if span.duration_sec <= self.max_segment_sec:
            return [span]

        sr = 16000
        win = int(0.08 * sr)
        cur_start = span.start_sec
        pieces: List[SpeechSpan] = []

        while (span.end_sec - cur_start) > self.max_segment_sec:
            # Search for quietest 80ms frame between 55% and 95% of max_segment_sec.
            search_lo = cur_start + self.max_segment_sec * 0.55
            search_hi = min(span.end_sec - self.min_segment_sec, cur_start + self.max_segment_sec * 0.95)
            if search_hi <= search_lo:
                split_pt = cur_start + self.max_segment_sec
            else:
                lo_idx = int(search_lo * sr)
                hi_idx = int(search_hi * sr)
                step = int(0.04 * sr)
                best_idx = lo_idx
                best_rms = float("inf")
                for idx in range(lo_idx, max(lo_idx + 1, hi_idx - win), step):
                    rms = float(np.sqrt(np.mean(np.square(audio_16k[idx : idx + win]))))
                    if rms < best_rms:
                        best_rms = rms
                        best_idx = idx + win // 2
                split_pt = best_idx / sr

            pieces.append(SpeechSpan(cur_start, split_pt))
            cur_start = split_pt

        if (span.end_sec - cur_start) >= 1.0:
            pieces.append(SpeechSpan(cur_start, span.end_sec))
        elif pieces:
            # Absorb tiny tail rather than creating a <1s fragment.
            pieces[-1] = SpeechSpan(pieces[-1].start_sec, span.end_sec)
        return pieces

    def segment(self, audio_16k: np.ndarray, max_merge_gap_sec: float = 0.85) -> List[SpeechSpan]:
        """Detect speech spans, merge micro-pauses, and bound durations for TTS training."""
        raw_spans = self.detect_raw_spans(audio_16k)
        if not raw_spans:
            return []

        merged: List[SpeechSpan] = [raw_spans[0]]
        for nxt in raw_spans[1:]:
            prev = merged[-1]
            gap = nxt.start_sec - prev.end_sec
            combined_dur = nxt.end_sec - prev.start_sec
            # Merge across brief intra-sentence breaths while respecting max_segment_sec.
            if gap <= max_merge_gap_sec and combined_dur <= self.max_segment_sec:
                merged[-1] = SpeechSpan(prev.start_sec, nxt.end_sec)
            else:
                merged.append(nxt)

        bounded: List[SpeechSpan] = []
        for sp in merged:
            bounded.extend(self._split_long_span(sp, audio_16k))
        return bounded
