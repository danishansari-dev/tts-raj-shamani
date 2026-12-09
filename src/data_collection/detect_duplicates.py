"""Multi-level duplicate detection across metadata, file hashes, and acoustic fingerprints."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np

from src.data_collection.manifest_schema import read_manifest, write_manifest
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def _canonical_episode_key(row: Dict[str, str]) -> Optional[str]:
    """Extract canonical Figuring Out episode key (e.g., FO297) to link YT mirrors to RSS masters."""
    title = row.get("video_title", "")
    fo_match = re.search(r"\bFO\s*0*(\d+)\b", title, re.IGNORECASE)
    if fo_match:
        return f"FO_{int(fo_match.group(1)):03d}"
    return None


def _normalized_title_key(title: str) -> str:
    """Normalize video title for fuzzy cross-platform matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", title.lower())
    tokens = [t for t in cleaned.split() if t not in {"raj", "shamani", "figuring", "out", "with", "podcast", "solo"}]
    return " ".join(tokens[:8])


def compute_audio_fingerprint(wav_path: Path, max_seconds: float = 45.0) -> np.ndarray:
    """Compute a normalized log-mel + MFCC summary vector over the opening window."""
    y, sr = librosa.load(str(wav_path), sr=16000, mono=True, duration=max_seconds)
    if len(y) < 16000:
        return np.zeros(40, dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    vec = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def detect_manifest_duplicates(manifest_path: Path, cosine_threshold: float = 0.985) -> Dict[str, int]:
    """Detect episode mirrors, exact SHA-256 matches, and acoustic duplicates."""
    rows = read_manifest(manifest_path)
    stats = {"total": len(rows), "episode_mirrors": 0, "hash_dupes": 0, "audio_dupes": 0}

    # Pass 1: Prefer official RSS master over YouTube mirror for identical FO episodes.
    rss_by_ep: Dict[str, str] = {}
    rss_by_title: Dict[str, str] = {}
    for row in rows:
        if row.get("source_type") == "podcast_rss":
            ep = _canonical_episode_key(row)
            if ep:
                rss_by_ep.setdefault(ep, row["source_id"])
            tkey = _normalized_title_key(row.get("video_title", ""))
            if len(tkey) >= 12:
                rss_by_title.setdefault(tkey, row["source_id"])

    for row in rows:
        if row.get("source_type") == "youtube":
            ep = _canonical_episode_key(row)
            tkey = _normalized_title_key(row.get("video_title", ""))
            canonical = rss_by_ep.get(ep or "") or rss_by_title.get(tkey)
            if canonical and canonical != row["source_id"]:
                row["duplicate_of"] = canonical
                if row.get("download_status") in {"", "pending"}:
                    row["download_status"] = "skipped_duplicate"
                stats["episode_mirrors"] += 1

    # Pass 2: Exact file SHA-256 deduplication across downloaded files.
    seen_hashes: Dict[str, str] = {}
    for row in rows:
        digest = row.get("sha256", "").strip()
        if not digest or row.get("duplicate_of"):
            continue
        if digest in seen_hashes:
            row["duplicate_of"] = seen_hashes[digest]
            stats["hash_dupes"] += 1
        else:
            seen_hashes[digest] = row["source_id"]

    # Pass 3: Acoustic MFCC cosine similarity on extracted WAVs.
    fingerprints: List[tuple[str, float, np.ndarray]] = []
    for row in rows:
        if row.get("duplicate_of"):
            continue
        wav_str = row.get("local_wav_path", "").strip()
        if not wav_str or not Path(wav_str).exists():
            continue
        dur = float(row.get("duration_sec") or 0.0)
        fp = compute_audio_fingerprint(Path(wav_str))
        matched_id = None
        for prev_id, prev_dur, prev_fp in fingerprints:
            if abs(dur - prev_dur) <= max(5.0, 0.05 * max(dur, prev_dur)):
                sim = float(np.dot(fp, prev_fp))
                if sim >= cosine_threshold:
                    matched_id = prev_id
                    break
        if matched_id:
            row["duplicate_of"] = matched_id
            stats["audio_dupes"] += 1
        else:
            fingerprints.append((row["source_id"], dur, fp))

    write_manifest(manifest_path, rows)
    logger.info(
        "Duplicate scan complete: episode_mirrors=%d, hash_dupes=%d, audio_dupes=%d",
        stats["episode_mirrors"],
        stats["hash_dupes"],
        stats["audio_dupes"],
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect duplicate sources and recordings.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--threshold", type=float, default=0.985)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    detect_manifest_duplicates(manifest_path, cosine_threshold=args.threshold)


if __name__ == "__main__":
    main()
