"""Speaker diarization, target speaker verification, and overlap detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from src.utils.config import get_logger, resolve_path

logger = get_logger(__name__)


@dataclass
class SpeakerVerificationResult:
    """Outcome of target-speaker and sub-window purity verification."""

    decision: str  # "accept", "review", or "reject"
    full_similarity: float
    min_window_similarity: float
    reason: str


class TargetSpeakerVerifier:
    """Uses SpeechBrain ECAPA-TDNN + optional Pyannote diarization to isolate Raj Shamani."""

    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        accept_threshold: float = 0.55,
        review_threshold: float = 0.40,
        device: str = "auto",
    ) -> None:
        self.accept_threshold = accept_threshold
        self.review_threshold = review_threshold
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        savedir = resolve_path(".cache/speechbrain_ecapa")
        savedir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        # Use LocalStrategy.COPY on Windows where unprivileged symlinks fail (WinError 1314).
        self.classifier = EncoderClassifier.from_hparams(
            source=model_source,
            savedir=str(savedir),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        self._pyannote_pipeline = self._try_init_pyannote()

    @staticmethod
    def _try_init_pyannote():
        """Load Pyannote diarization pipeline only if HF_TOKEN is explicitly provided."""
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        if not token:
            return None
        try:
            from pyannote.audio import Pipeline

            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
            logger.info("Pyannote speaker-diarization-3.1 enabled.")
            return pipeline
        except Exception as exc:
            logger.warning("Pyannote unavailable (%s); using ECAPA sub-window verification.", exc)
            return None

    def embed_16k(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 192-D ECAPA-TDNN speaker embedding from 16 kHz waveform."""
        # Cap length to 5s (80k samples) to keep CPU allocator buffers small on low-RAM hosts.
        clipped = audio_16k[:80000].astype(np.float32)
        wav = torch.from_numpy(clipped).unsqueeze(0)
        with torch.inference_mode():
            emb = self.classifier.encode_batch(wav).squeeze().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 1e-8 else emb

    def build_centroid_from_clips(self, clips_16k: List[np.ndarray], save_path: Optional[Path] = None) -> np.ndarray:
        """Build a robust speaker centroid via outlier-trimmed averaging over verified solo clips."""
        if not clips_16k:
            raise ValueError("Cannot build target speaker centroid from zero clips.")
        embs = np.stack([self.embed_16k(c) for c in clips_16k], axis=0)
        # Initial median embedding resists any stray intro voiceover or music segment.
        init_centroid = np.median(embs, axis=0)
        init_centroid /= max(float(np.linalg.norm(init_centroid)), 1e-8)

        sims = embs @ init_centroid
        cutoff = max(0.45, float(np.percentile(sims, 20)))
        inliers = embs[sims >= cutoff]
        if len(inliers) == 0:
            inliers = embs
        centroid = np.mean(inliers, axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(save_path), centroid)
        logger.info("Built target speaker centroid from %d/%d inlier solo clips.", len(inliers), len(clips_16k))
        return centroid

    def embed_batch_16k(self, clips_16k: List[np.ndarray]) -> np.ndarray:
        """Compute L2-normalized 192-D ECAPA-TDNN embeddings in one padded batch."""
        if not clips_16k:
            return np.zeros((0, 192), dtype=np.float32)
        trimmed = [c[:80000].astype(np.float32) for c in clips_16k]
        max_len = max(len(c) for c in trimmed)
        batch = torch.zeros((len(trimmed), max_len), dtype=torch.float32, device=self.device)
        wav_lens = torch.zeros(len(trimmed), dtype=torch.float32, device=self.device)
        for idx, c in enumerate(trimmed):
            batch[idx, : len(c)] = torch.from_numpy(c).to(self.device)
            wav_lens[idx] = len(c) / float(max_len)
        with torch.inference_mode():
            embs = self.classifier.encode_batch(batch, wav_lens).squeeze(1).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return embs / norms

    def verify_segment(
        self,
        audio_16k: np.ndarray,
        centroid: np.ndarray,
        window_sec: float = 2.5,
        hop_sec: float = 2.0,
    ) -> SpeakerVerificationResult:
        """Verify full-clip and voiced sub-window purity in a single batched forward pass.

        Sub-window verification detects mid-clip speaker switches and overlapping speech
        while skipping quiet pause windows that lack sufficient vocal frames.
        """
        win_samples = int(window_sec * 16000)
        hop_samples = int(hop_sec * 16000)
        clip_rms = float(np.sqrt(np.mean(np.square(audio_16k)))) + 1e-8

        windows: List[np.ndarray] = [audio_16k[:80000]]
        if len(audio_16k) > win_samples:
            for start in range(0, len(audio_16k) - win_samples + 1, hop_samples):
                win = audio_16k[start : start + win_samples]
                win_rms = float(np.sqrt(np.mean(np.square(win))))
                # Ignore silent/pause windows so natural breaths do not mimic speaker change.
                if win_rms >= 0.35 * clip_rms:
                    windows.append(win)

        embs = self.embed_batch_16k(windows)
        sims = (embs @ centroid).tolist()
        full_sim = float(sims[0])
        sub_sims = [float(s) for s in sims[1:]] if len(sims) > 1 else [full_sim]

        min_sim = min(sub_sims)
        min_window_accept = max(0.36, self.accept_threshold - 0.17)

        if full_sim >= self.accept_threshold and min_sim >= min_window_accept:
            return SpeakerVerificationResult("accept", full_sim, min_sim, "verified_target_speaker")

        if full_sim < self.review_threshold or min_sim < (self.review_threshold - 0.12):
            reason = "other_speaker_or_overlap" if full_sim >= self.review_threshold else "wrong_speaker"
            return SpeakerVerificationResult("reject", full_sim, min_sim, f"{reason}:full={full_sim:.3f},min={min_sim:.3f}")

        return SpeakerVerificationResult(
            "review",
            full_sim,
            min_sim,
            f"uncertain_speaker_or_overlap:full={full_sim:.3f},min={min_sim:.3f}",
        )

    def pyannote_turns_if_available(self, wav_path: Path) -> Optional[List[Tuple[float, float, str]]]:
        """Run optional Pyannote diarization when HF_TOKEN is configured."""
        if self._pyannote_pipeline is None:
            return None
        diarization = self._pyannote_pipeline(str(wav_path))
        return [(float(turn.start), float(turn.end), str(spk)) for turn, _, spk in diarization.itertracks(yield_label=True)]
