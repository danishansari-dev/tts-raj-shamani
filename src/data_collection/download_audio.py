"""Authorized audio acquisition for validated RSS enclosures and compliant public videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import requests
import urllib3.util.connection as urllib3_cn

from src.data_collection.manifest_schema import read_manifest, write_manifest
from src.data_collection.validate_sources import validate_single_row
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def _force_ipv4() -> None:
    """Prevent Windows IPv6 connection stalls during CDN downloads."""
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a downloaded file in 1 MB chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_rss_enclosure(url: str, dest_dir: Path, source_id: str) -> Path:
    """Stream an official podcast RSS audio enclosure via HTTP without DRM or scraping."""
    _force_ipv4()
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Determine extension safely from URL path before query string.
    clean_path = url.split("?")[0].lower()
    ext = ".m4a" if clean_path.endswith(".m4a") else ".mp3"
    out_path = dest_dir / f"{source_id}{ext}"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    tmp_path = out_path.with_suffix(ext + ".part")
    with requests.get(
        url,
        stream=True,
        timeout=60,
        headers={"User-Agent": "RajShamaniTTS-Collector/1.0"},
        allow_redirects=True,
    ) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=262144):
                if chunk:
                    handle.write(chunk)

    if tmp_path.stat().st_size < 10_000:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded enclosure too small for {source_id}")

    tmp_path.replace(out_path)
    return out_path


def select_original_youtube_audio_format(info: Dict) -> Optional[str]:
    """Return an audio-only format_id excluding AI auto-dubbed tracks."""
    formats = info.get("formats") or []
    audio_candidates = []
    for fmt in formats:
        if fmt.get("vcodec") != "none" or fmt.get("acodec") in (None, "none"):
            continue
        note = f"{fmt.get('format_note', '')} {fmt.get('format', '')}".lower()
        # Reject YouTube AI auto-dubbed tracks so synthetic voices never enter the dataset.
        if "dubbed" in note or "auto-dubbed" in note:
            continue
        abr = float(fmt.get("abr") or fmt.get("tbr") or 0.0)
        audio_candidates.append((abr, str(fmt.get("format_id"))))
    if not audio_candidates:
        return None
    audio_candidates.sort(reverse=True)
    return audio_candidates[0][1]


def download_youtube_compliant(url: str, dest_dir: Path, source_id: str) -> tuple[Optional[Path], str]:
    """Download original audio via yt-dlp ONLY if unrestricted; never bypass DRM/login/gates."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Inspect metadata first with zero bypass/cookie/extractor-workaround flags.
    probe = subprocess.run(
        ["yt-dlp", "--dump-single-json", "--no-playlist", "--no-warnings", url],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if probe.returncode != 0:
        err = (probe.stderr or "").strip().splitlines()[-1:] or ["yt-dlp probe failed"]
        return None, f"skipped_restricted:{err[0][:120]}"

    info = json.loads(probe.stdout)
    if info.get("is_live") or info.get("drm"):
        return None, "skipped_restricted:live_or_drm"

    fmt_id = select_original_youtube_audio_format(info)
    if not fmt_id:
        return None, "skipped_no_non_dubbed_audio"

    template = str(dest_dir / f"{source_id}.%(ext)s")
    dl = subprocess.run(
        ["yt-dlp", "-f", fmt_id, "--no-playlist", "-o", template, url],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if dl.returncode != 0:
        err = (dl.stderr or "").strip().splitlines()[-1:] or ["yt-dlp download failed"]
        return None, f"skipped_restricted:{err[0][:120]}"

    matches = [p for p in dest_dir.glob(f"{source_id}.*") if not p.name.endswith(".part")]
    if not matches:
        return None, "failed_missing_output"
    return matches[0], "downloaded"


def download_sources(
    manifest_path: Path,
    raw_dir: Path,
    limit: int = 10,
    solo_only: bool = False,
    source_types: Optional[List[str]] = None,
    min_duration_sec: float = 30.0,
) -> List[Dict[str, str]]:
    """Download up to `limit` validated, authorized, non-duplicate recordings."""
    rows = read_manifest(manifest_path)
    media_dir = raw_dir / "media"
    downloaded_count = 0

    for row in rows:
        if downloaded_count >= limit:
            break
        if row.get("duplicate_of"):
            continue
        if source_types and row.get("source_type") not in source_types:
            continue
        if solo_only and row.get("other_speakers") != "No":
            continue
        if row.get("download_status") == "downloaded" and row.get("local_raw_path"):
            if Path(row["local_raw_path"]).exists():
                continue

        ok, reason = validate_single_row(row, min_duration_sec=min_duration_sec)
        if not ok:
            logger.debug("Skipping %s (%s)", row["source_id"], reason)
            continue

        sid = row["source_id"]
        stype = row["source_type"]
        logger.info("Acquiring %s (%s)...", sid, row["video_title"][:60])

        try:
            if stype == "podcast_rss":
                out_path = download_rss_enclosure(row["enclosure_url"], media_dir, sid)
                status = "downloaded"
            elif stype == "youtube":
                out_path, status = download_youtube_compliant(row["source_url"], media_dir, sid)
            else:
                continue

            if out_path is not None and out_path.exists():
                row["local_raw_path"] = str(out_path)
                row["sha256"] = compute_sha256(out_path)
                row["download_status"] = "downloaded"
                downloaded_count += 1
                logger.info("Downloaded %s -> %s (%.2f MB)", sid, out_path.name, out_path.stat().st_size / 1e6)
            else:
                row["download_status"] = status
                logger.warning("Skipped %s: %s", sid, status)
        except Exception as exc:
            row["download_status"] = f"failed:{type(exc).__name__}"
            logger.error("Failed downloading %s: %s", sid, exc)

        # Persist incrementally so partial runs remain resumable.
        write_manifest(manifest_path, rows)

    logger.info("Acquisition pass complete: downloaded %d new recordings.", downloaded_count)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download authorized Raj Shamani recordings.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--solo-only", action="store_true")
    parser.add_argument("--source-type", choices=["podcast_rss", "youtube"], default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    raw_dir = resolve_path(cfg["collection"]["raw_dir"])
    min_dur = float(cfg["collection"].get("min_duration_sec", 30))
    types = [args.source_type] if args.source_type else None

    download_sources(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        limit=args.limit,
        solo_only=args.solo_only,
        source_types=types,
        min_duration_sec=min_dur,
    )


if __name__ == "__main__":
    main()
