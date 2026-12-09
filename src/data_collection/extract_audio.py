"""Audio extraction and integrity verification using FFprobe and FFmpeg."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import soundfile as sf

from src.data_collection.manifest_schema import format_duration_hms, read_manifest, write_manifest
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def probe_audio_file(file_path: Path) -> Dict[str, float | int | str]:
    """Inspect an audio/media file via ffprobe and return basic stream metrics."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels:format=duration",
            "-of",
            "json",
            str(file_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {file_path}: {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio stream found in {file_path}")
    stream = streams[0]
    fmt = payload.get("format") or {}
    return {
        "codec": str(stream.get("codec_name", "")),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "duration_sec": float(fmt.get("duration") or 0.0),
    }


def check_wav_integrity(wav_path: Path, min_duration_sec: float = 10.0) -> Tuple[bool, Dict[str, float | int | str]]:
    """Verify extracted WAV is readable, non-empty, and has audible energy."""
    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        return False, {"reason": "missing_or_empty"}

    info = sf.info(str(wav_path))
    if info.duration < min_duration_sec:
        return False, {"reason": f"duration_too_short:{info.duration:.2f}s"}

    # Stream in chunks to keep RAM footprint tiny on long 2-hour podcasts.
    sum_sq = 0.0
    total_frames = 0
    peak = 0.0
    with sf.SoundFile(str(wav_path), mode="r") as handle:
        while True:
            block = handle.read(frames=info.samplerate * 10, dtype="float32", always_2d=False)
            if len(block) == 0:
                break
            sum_sq += float(np.sum(np.square(block)))
            block_peak = float(np.max(np.abs(block)))
            if block_peak > peak:
                peak = block_peak
            total_frames += len(block)

    rms = float(np.sqrt(sum_sq / max(total_frames, 1)))
    if rms < 1e-4 or peak < 1e-3:
        return False, {"reason": f"near_silent:rms={rms:.6f}"}

    return True, {
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "duration_sec": float(info.duration),
        "rms": rms,
        "peak": peak,
    }


def extract_to_wav(raw_path: Path, out_wav: Path, target_sr: int = 48000, channels: int = 1) -> Path:
    """Convert raw media file to uncompressed PCM 16-bit WAV at target sample rate."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_wav.with_suffix(".wav.tmp")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(target_sr),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        tmp_wav.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed for {raw_path}: {proc.stderr.strip()}")
    tmp_wav.replace(out_wav)
    return out_wav


def extract_all_downloaded(
    manifest_path: Path,
    raw_dir: Path,
    target_sr: int = 48000,
    channels: int = 1,
    min_duration_sec: float = 10.0,
) -> Dict[str, int]:
    """Extract WAV files for all downloaded manifest entries lacking verified WAVs."""
    rows = read_manifest(manifest_path)
    wav_dir = raw_dir / "wav"
    stats = {"processed": 0, "skipped": 0, "failed": 0}

    for row in rows:
        if row.get("download_status") != "downloaded":
            continue
        if row.get("duplicate_of"):
            stats["skipped"] += 1
            continue

        raw_path = Path(row.get("local_raw_path", ""))
        if not raw_path.exists():
            continue

        wav_path = wav_dir / f"{row['source_id']}.wav"
        if wav_path.exists() and row.get("local_wav_path"):
            ok, _ = check_wav_integrity(wav_path, min_duration_sec=min_duration_sec)
            if ok:
                stats["skipped"] += 1
                continue

        try:
            probe = probe_audio_file(raw_path)
            extract_to_wav(raw_path, wav_path, target_sr=target_sr, channels=channels)
            ok, metrics = check_wav_integrity(wav_path, min_duration_sec=min_duration_sec)
            if not ok:
                wav_path.unlink(missing_ok=True)
                row["download_status"] = f"corrupt:{metrics.get('reason')}"
                stats["failed"] += 1
                logger.warning("Integrity check failed for %s: %s", row["source_id"], metrics)
            else:
                row["local_wav_path"] = str(wav_path)
                row["sample_rate"] = str(metrics["sample_rate"])
                row["duration_sec"] = f"{float(metrics['duration_sec']):.2f}"
                row["duration"] = format_duration_hms(float(metrics["duration_sec"]))
                if f"orig_sr={probe['sample_rate']}" not in row.get("notes", ""):
                    row["notes"] = f"{row.get('notes', '')} [orig_sr={probe['sample_rate']}Hz,codec={probe['codec']}]".strip()
                stats["processed"] += 1
                logger.info(
                    "Extracted %s -> %s (%.1fs, %d Hz)",
                    row["source_id"],
                    wav_path.name,
                    float(metrics["duration_sec"]),
                    int(metrics["sample_rate"]),
                )
        except Exception as exc:
            stats["failed"] += 1
            row["download_status"] = f"extract_failed:{type(exc).__name__}"
            logger.error("Failed extracting %s: %s", row["source_id"], exc)

        write_manifest(manifest_path, rows)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 48kHz WAV audio from downloaded raw media.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    raw_dir = resolve_path(cfg["collection"]["raw_dir"])
    sr = int(cfg["collection"].get("raw_sample_rate", 48000))
    ch = int(cfg["collection"].get("channels", 1))
    min_dur = float(cfg["collection"].get("min_duration_sec", 30))
    extract_all_downloaded(manifest_path, raw_dir, target_sr=sr, channels=ch, min_duration_sec=min_dur)


if __name__ == "__main__":
    main()
