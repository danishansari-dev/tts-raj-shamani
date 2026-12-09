"""Phase 3 end-to-end speaker isolation, filtering, and manual-review routing pipeline."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import soxr
import torch

from src.audio_processing.normalize import (
    normalize_rms_and_peak,
    remove_dc_and_rumble,
    trim_edge_silence,
)
from src.audio_processing.quality_filter import assess_segment_quality
from src.audio_processing.vad_segmenter import SileroSegmenter
from src.data_collection.manifest_schema import read_manifest
from src.diarization.speaker_diarizer import TargetSpeakerVerifier
from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)

SEGMENT_FIELDS = [
    "segment_id",
    "source_id",
    "audio_file",
    "duration_sec",
    "sample_rate",
    "quality",
    "speaker_sim_full",
    "speaker_sim_min",
    "snr_db",
    "music_bed_score",
    "status",
    "rejection_reason",
    "start_sec",
    "end_sec",
    "language_hint",
]


def _waveform_digest(audio: np.ndarray) -> str:
    """Quantize audio lightly to detect duplicate speech segments across sources."""
    quantized = np.round(audio[: min(len(audio), 48000)] * 100.0).astype(np.int16)
    return hashlib.md5(quantized.tobytes()).hexdigest()


def _load_16k_streaming(wav_path: Path) -> np.ndarray:
    """Decode/downsample WAV to 16 kHz mono rapidly via FFmpeg without Python memory spikes."""
    import subprocess

    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 16k downsample failed for {wav_path}: {proc.stderr.decode(errors='ignore')}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _read_wav_slice(wav_path: Path, start_sec: float, end_sec: float, target_sr: int) -> np.ndarray:
    """Seek and read only a bounded segment from disk to avoid loading multi-hour WAVs."""
    info = sf.info(str(wav_path))
    start_frame = max(0, int(start_sec * info.samplerate))
    end_frame = min(info.frames, int(end_sec * info.samplerate))
    num_frames = max(0, end_frame - start_frame)
    if num_frames == 0:
        return np.zeros(0, dtype=np.float32)
    with sf.SoundFile(str(wav_path), mode="r") as handle:
        handle.seek(start_frame)
        clip = handle.read(frames=num_frames, dtype="float32", always_2d=False)
    if clip.ndim > 1:
        clip = np.mean(clip, axis=1)
    if info.samplerate != target_sr:
        clip = soxr.resample(clip, info.samplerate, target_sr)
    return clip.astype(np.float32)


def _load_or_build_centroid(
    rows: List[Dict[str, str]],
    verifier: TargetSpeakerVerifier,
    segmenter: SileroSegmenter,
    centroid_path: Path,
) -> np.ndarray:
    """Enroll Raj Shamani's voiceprint from verified solo recordings."""
    if centroid_path.exists():
        logger.info("Loaded existing target speaker centroid: %s", centroid_path)
        return np.load(str(centroid_path))

    enrollment_clips: List[np.ndarray] = []
    # Prefer verified solo high-studio episodes for pristine speaker enrollment.
    solo_rows = [
        r
        for r in rows
        if r.get("download_status") == "downloaded"
        and r.get("other_speakers") == "No"
        and not r.get("duplicate_of")
        and Path(r.get("local_wav_path", "")).exists()
    ]
    if not solo_rows:
        raise RuntimeError("No downloaded solo WAV recordings available to build target speaker centroid.")

    for r in solo_rows[:4]:
        wav_path = Path(r["local_wav_path"])
        audio_16k = _load_16k_streaming(wav_path)
        spans = segmenter.segment(audio_16k)
        # Skip the first 45s of each episode to avoid podcast intro jingles/music.
        clean_spans = [s for s in spans if s.start_sec >= 45.0 and 4.0 <= s.duration_sec <= 16.0]
        for sp in clean_spans[:8]:
            clip_16k = audio_16k[int(sp.start_sec * 16000) : int(sp.end_sec * 16000)].copy()
            qa = assess_segment_quality(clip_16k, 16000)
            if qa.passed:
                enrollment_clips.append(clip_16k[:80000])
        del audio_16k
        gc.collect()
        if len(enrollment_clips) >= 24:
            break

    if len(enrollment_clips) < 5:
        raise RuntimeError(f"Only found {len(enrollment_clips)} clean enrollment clips; cannot build centroid safely.")
    return verifier.build_centroid_from_clips(enrollment_clips, save_path=centroid_path)


def run_isolation_pipeline(
    cfg: Dict,
    source_ids: Optional[List[str]] = None,
    max_sources: Optional[int] = None,
) -> Dict[str, int]:
    """Process extracted raw WAVs into verified single-speaker segments and rejection logs."""
    setup_project_env()
    # Keep CPU thread pools modest to avoid allocator fragmentation on 8 GB hosts.
    torch.set_num_threads(2)

    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    processed_dir = resolve_path(cfg["collection"]["processed_dir"])
    rejected_dir = resolve_path(cfg["collection"]["rejected_dir"])
    review_dir = rejected_dir / "review_queue"
    processed_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    ap_cfg = cfg["audio_processing"]
    diar_cfg = cfg["diarization"]
    target_sr = int(ap_cfg.get("target_sample_rate", 48000))

    rows = read_manifest(manifest_path)
    segmenter = SileroSegmenter(
        min_segment_sec=float(ap_cfg.get("min_segment_sec", 3.0)),
        max_segment_sec=float(ap_cfg.get("max_segment_sec", 20.0)),
    )
    verifier = TargetSpeakerVerifier(
        model_source=str(diar_cfg.get("speaker_embedding_model", "speechbrain/spkrec-ecapa-voxceleb")),
        accept_threshold=float(diar_cfg.get("similarity_accept_threshold", 0.55)),
        review_threshold=float(diar_cfg.get("similarity_review_threshold", 0.40)),
    )

    centroid_path = resolve_path("dataset/raj_shamani_centroid.npy")
    centroid = _load_or_build_centroid(rows, verifier, segmenter, centroid_path)

    candidates = [
        r
        for r in rows
        if r.get("download_status") == "downloaded"
        and not r.get("duplicate_of")
        and Path(r.get("local_wav_path", "")).exists()
        and (not source_ids or r["source_id"] in source_ids)
    ]
    if max_sources is not None:
        candidates = candidates[:max_sources]

    index_path = resolve_path("dataset/segments_index.csv")
    rej_log_path = rejected_dir / "rejection_log.csv"
    rev_queue_path = resolve_path("dataset/review_queue.csv")

    all_by_id = _read_existing_csv(index_path)
    rej_by_id = _read_existing_csv(rej_log_path)
    rev_by_id = _read_existing_csv(rev_queue_path)
    seen_digests: set[str] = set()
    counts = {"sources": len(candidates), "accepted": 0, "rejected": 0, "review": 0, "accepted_sec": 0.0}

    for row in candidates:
        sid = row["source_id"]
        wav_path = Path(row["local_wav_path"])
        logger.info("Isolating target speaker from %s (%s)...", sid, wav_path.name)

        audio_16k = _load_16k_streaming(wav_path)
        spans = segmenter.segment(audio_16k)
        del audio_16k
        gc.collect()
        logger.info("  %s -> Silero VAD yielded %d candidate spans.", sid, len(spans))

        src_proc_dir = processed_dir / sid
        src_rej_dir = rejected_dir / sid
        src_proc_dir.mkdir(parents=True, exist_ok=True)
        src_rej_dir.mkdir(parents=True, exist_ok=True)

        for idx, sp in enumerate(spans):
            seg_id = f"{sid}_seg{idx:04d}"
            raw_clip = _read_wav_slice(wav_path, sp.start_sec, sp.end_sec, target_sr)
            cleaned = remove_dc_and_rumble(raw_clip, target_sr)
            cleaned = trim_edge_silence(
                cleaned,
                target_sr,
                max_trailing_silence_sec=float(ap_cfg.get("max_trailing_silence_sec", 0.35)),
            )
            cleaned = normalize_rms_and_peak(
                cleaned,
                target_dbfs=-20.0,
                peak_limit_db=float(ap_cfg.get("peak_limit_db", -1.0)),
            )

            qa = assess_segment_quality(
                cleaned,
                target_sr,
                min_duration_sec=float(ap_cfg.get("min_segment_sec", 3.0)),
                max_duration_sec=float(ap_cfg.get("max_segment_sec", 25.0)),
                min_snr_db=float(ap_cfg.get("min_snr_db", 15.0)),
                max_music_ratio=float(ap_cfg.get("max_music_energy_ratio", 0.35)),
                clipping_threshold=float(ap_cfg.get("clipping_threshold", 0.99)),
                max_clipping_ratio=float(ap_cfg.get("max_clipping_ratio", 0.005)),
            )

            clip_16k = soxr.resample(cleaned, target_sr, 16000)
            digest = _waveform_digest(clip_16k)
            is_dup = digest in seen_digests
            seen_digests.add(digest)

            dur_sec = len(cleaned) / float(target_sr)
            status = "accepted"
            reason = ""
            spk_full = 0.0
            spk_min = 0.0

            # Fast quality & deduplication gates execute before neural speaker embedding.
            if is_dup:
                status = "rejected"
                reason = "duplicate_segment"
            elif not qa.passed:
                status = "rejected"
                reason = qa.rejection_reason
            else:
                spk_res = verifier.verify_segment(clip_16k, centroid)
                spk_full = spk_res.full_similarity
                spk_min = spk_res.min_window_similarity
                if spk_res.decision == "reject":
                    status = "rejected"
                    reason = spk_res.reason
                elif spk_res.decision == "review":
                    status = "review"
                    reason = spk_res.reason

            if status == "accepted":
                out_path = src_proc_dir / f"{seg_id}.wav"
                counts["accepted"] += 1
                counts["accepted_sec"] += dur_sec
            elif status == "review":
                out_path = review_dir / f"{seg_id}.wav"
                counts["review"] += 1
            else:
                out_path = src_rej_dir / f"{seg_id}.wav"
                counts["rejected"] += 1

            sf.write(str(out_path), cleaned, target_sr, subtype="PCM_16")
            rel_out = str(out_path.relative_to(resolve_path("."))).replace("\\", "/")

            record = {
                "segment_id": seg_id,
                "source_id": sid,
                "audio_file": rel_out,
                "duration_sec": f"{dur_sec:.2f}",
                "sample_rate": str(target_sr),
                "quality": qa.quality_tier if status == "accepted" else status,
                "speaker_sim_full": f"{spk_full:.4f}",
                "speaker_sim_min": f"{spk_min:.4f}",
                "snr_db": str(qa.metrics.get("snr_db", "")),
                "music_bed_score": str(qa.metrics.get("music_bed_score", "")),
                "status": status,
                "rejection_reason": reason,
                "start_sec": f"{sp.start_sec:.2f}",
                "end_sec": f"{sp.end_sec:.2f}",
                "language_hint": row.get("language", ""),
            }
            all_by_id[seg_id] = record
            if status == "rejected":
                rej_by_id[seg_id] = record
                rev_by_id.pop(seg_id, None)
            elif status == "review":
                rev_by_id[seg_id] = record
                rej_by_id.pop(seg_id, None)
            else:
                rej_by_id.pop(seg_id, None)
                rev_by_id.pop(seg_id, None)

            if (idx + 1) % 25 == 0 or idx + 1 == len(spans):
                logger.info(
                    "  %s progress %d/%d | acc=%d (%.1fm) rev=%d rej=%d",
                    sid,
                    idx + 1,
                    len(spans),
                    counts["accepted"],
                    counts["accepted_sec"] / 60.0,
                    counts["review"],
                    counts["rejected"],
                )

        # Persist incrementally after each source so long runs are crash-safe.
        _write_csv(index_path, SEGMENT_FIELDS, sorted(all_by_id.values(), key=lambda r: r["segment_id"]))
        _write_csv(rej_log_path, SEGMENT_FIELDS, sorted(rej_by_id.values(), key=lambda r: r["segment_id"]))
        _write_csv(rev_queue_path, SEGMENT_FIELDS, sorted(rev_by_id.values(), key=lambda r: r["segment_id"]))

    _write_csv(index_path, SEGMENT_FIELDS, sorted(all_by_id.values(), key=lambda r: r["segment_id"]))
    _write_csv(rej_log_path, SEGMENT_FIELDS, sorted(rej_by_id.values(), key=lambda r: r["segment_id"]))
    _write_csv(rev_queue_path, SEGMENT_FIELDS, sorted(rev_by_id.values(), key=lambda r: r["segment_id"]))

    logger.info(
        "Isolation complete across %d sources: accepted=%d (%.1f min), review=%d, rejected=%d",
        counts["sources"],
        counts["accepted"],
        counts["accepted_sec"] / 60.0,
        counts["review"],
        counts["rejected"],
    )
    return counts


def _read_existing_csv(path: Path) -> Dict[str, Dict[str, str]]:
    """Load existing segment CSV rows keyed by segment_id for incremental/resumable runs."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["segment_id"]: row for row in csv.DictReader(handle) if row.get("segment_id")}


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    """Write segment tracking CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 speaker isolation and audio quality filtering.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--source-ids", nargs="*", default=None)
    parser.add_argument("--max-sources", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_isolation_pipeline(cfg, source_ids=args.source_ids, max_sources=args.max_sources)


if __name__ == "__main__":
    main()
