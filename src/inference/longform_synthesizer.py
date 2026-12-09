"""Long-form YouTube narration pipeline with paragraph caching and partial regeneration."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import soundfile as sf

from src.inference.audio_postprocess import adjust_speed_ffmpeg, export_audio_file, stitch_chunks_with_pauses
from src.inference.text_chunker import ScriptChunk, chunk_script, split_paragraphs
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


class LongFormSynthesizer:
    """Synthesizes multi-paragraph scripts chunk-by-chunk with paragraph regeneration support."""

    def __init__(
        self,
        engine: Any,
        config_path: str | Path = "configs/inference_config.yaml",
    ) -> None:
        self.engine = engine
        self.cfg: Dict[str, Any] = load_yaml(config_path)
        self.lf_cfg = self.cfg.get("long_form", {})
        self.exp_cfg = self.cfg.get("export", {})

    def _synthesize_paragraph(
        self,
        para_idx: int,
        para_text: str,
        speed: float,
        seed: int,
    ) -> tuple[np.ndarray, int]:
        """Synthesize all sentence chunks within a single paragraph and stitch them smoothly."""
        chunks: List[ScriptChunk] = chunk_script(
            para_text,
            target_chars=int(self.lf_cfg.get("target_chars_per_chunk", 180)),
            max_chars=int(self.lf_cfg.get("max_chars_per_chunk", 260)),
        )
        rendered: List[tuple[np.ndarray, bool]] = []
        sr_out = 48000
        for c in chunks:
            wav, sr_out = self.engine.synthesize_chunk(c.text, seed=seed + c.chunk_idx)
            if abs(speed - 1.0) >= 0.01:
                wav = adjust_speed_ffmpeg(wav, sr_out, speed)
            rendered.append((wav, False))

        stitched = stitch_chunks_with_pauses(
            rendered,
            sample_rate=sr_out,
            sentence_pause_ms=int(self.lf_cfg.get("sentence_pause_ms", 280)),
            paragraph_pause_ms=int(self.lf_cfg.get("paragraph_pause_ms", 650)),
            crossfade_ms=int(self.lf_cfg.get("crossfade_ms", 20)),
        )
        return stitched, sr_out

    def generate_script(
        self,
        script: str,
        language: str = "Hinglish",
        speed: float = 1.0,
        sample_rate: int = 48000,
        seed: int = 42,
        job_id: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Generate full long-form narration, caching paragraph audio for instant re-renders."""
        t0 = time.perf_counter()
        paragraphs = split_paragraphs(script)
        if not paragraphs:
            raise ValueError("Input script contains no text.")

        jid = job_id or uuid.uuid4().hex[:12]
        job_dir = resolve_path(self.exp_cfg.get("output_dir", "outputs")) / "jobs" / jid
        job_dir.mkdir(parents=True, exist_ok=True)

        para_waves: List[tuple[np.ndarray, bool]] = []
        native_sr = 48000

        for idx, para_text in enumerate(paragraphs):
            if progress_cb:
                progress_cb(idx, len(paragraphs), f"Synthesizing paragraph {idx + 1}/{len(paragraphs)}")
            wav, native_sr = self._synthesize_paragraph(idx, para_text, speed=speed, seed=seed + idx * 100)
            para_path = job_dir / f"p_{idx:03d}.wav"
            sf.write(str(para_path), wav, native_sr, subtype="PCM_16")
            para_waves.append((wav, True))

        full_audio = stitch_chunks_with_pauses(
            para_waves,
            sample_rate=native_sr,
            sentence_pause_ms=int(self.lf_cfg.get("sentence_pause_ms", 280)),
            paragraph_pause_ms=int(self.lf_cfg.get("paragraph_pause_ms", 650)),
            crossfade_ms=int(self.lf_cfg.get("crossfade_ms", 20)),
        )

        wav_out = export_audio_file(full_audio, native_sr, job_dir / "full.wav", target_sr=sample_rate)
        mp3_out = export_audio_file(
            full_audio,
            native_sr,
            job_dir / "full.mp3",
            target_sr=sample_rate,
            mp3_bitrate=str(self.exp_cfg.get("mp3_bitrate", "192k")),
        )

        elapsed = round(time.perf_counter() - t0, 3)
        dur_sec = round(len(full_audio) / float(native_sr), 3)
        meta = {
            "job_id": jid,
            "language": language,
            "speed": speed,
            "sample_rate": sample_rate,
            "paragraphs": paragraphs,
            "duration_sec": dur_sec,
            "generation_time_sec": elapsed,
            "rtf": round(elapsed / max(dur_sec, 1e-4), 4),
            "wav_path": str(wav_out),
            "mp3_path": str(mp3_out),
        }
        (job_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if progress_cb:
            progress_cb(len(paragraphs), len(paragraphs), "Completed")
        return meta

    def regenerate_paragraph(self, job_id: str, paragraph_idx: int, new_text: Optional[str] = None, seed: int = 99) -> Dict[str, Any]:
        """Regenerate a single paragraph in an existing job and re-stitch full WAV/MP3 outputs."""
        job_dir = resolve_path(self.exp_cfg.get("output_dir", "outputs")) / "jobs" / job_id
        meta_path = job_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Job metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        paragraphs: List[str] = meta["paragraphs"]
        if paragraph_idx < 0 or paragraph_idx >= len(paragraphs):
            raise IndexError(f"paragraph_idx {paragraph_idx} out of bounds (0..{len(paragraphs) - 1})")

        if new_text is not None and new_text.strip():
            paragraphs[paragraph_idx] = new_text.strip()

        t0 = time.perf_counter()
        wav, native_sr = self._synthesize_paragraph(
            paragraph_idx, paragraphs[paragraph_idx], speed=float(meta["speed"]), seed=seed + paragraph_idx
        )
        sf.write(str(job_dir / f"p_{paragraph_idx:03d}.wav"), wav, native_sr, subtype="PCM_16")

        para_waves: List[tuple[np.ndarray, bool]] = []
        for idx in range(len(paragraphs)):
            pwav, psr = sf.read(str(job_dir / f"p_{idx:03d}.wav"), dtype="float32")
            native_sr = psr
            para_waves.append((pwav, True))

        full_audio = stitch_chunks_with_pauses(
            para_waves,
            sample_rate=native_sr,
            sentence_pause_ms=int(self.lf_cfg.get("sentence_pause_ms", 280)),
            paragraph_pause_ms=int(self.lf_cfg.get("paragraph_pause_ms", 650)),
            crossfade_ms=int(self.lf_cfg.get("crossfade_ms", 20)),
        )
        sr_out = int(meta["sample_rate"])
        export_audio_file(full_audio, native_sr, job_dir / "full.wav", target_sr=sr_out)
        export_audio_file(full_audio, native_sr, job_dir / "full.mp3", target_sr=sr_out)

        meta["duration_sec"] = round(len(full_audio) / float(native_sr), 3)
        meta["last_regenerated_paragraph"] = paragraph_idx
        meta["last_regen_time_sec"] = round(time.perf_counter() - t0, 3)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta
