"""Authorization, URL provenance, and metadata validation for source_manifest.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

from src.data_collection.manifest_schema import (
    AUTHORIZED_RIGHTS_VALUES,
    parse_duration_to_seconds,
    read_manifest,
    write_manifest,
)
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)

# Domains strictly owned or officially syndicated by Raj Shamani / his podcast host.
ALLOWED_RSS_HOSTS = {"anchor.fm", "d3ctxlq1ktw2nl.cloudfront.net", "podcasters.spotify.com"}
ALLOWED_YOUTUBE_HOSTS = {"www.youtube.com", "youtube.com", "youtu.be"}
ALLOWED_OFFICIAL_CHANNELS = {
    "Figuring Out with Raj Shamani (Official RSS)",
    "Raj Shamani (@rajshamani)",
    "Raj Shamani Clips (@rajshamaniclips)",
}


def validate_single_row(row: Dict[str, str], min_duration_sec: float = 30.0) -> Tuple[bool, str]:
    """Validate whether a source row is authorized and technically eligible for download."""
    rights = row.get("rights_status", "").strip()
    if rights not in AUTHORIZED_RIGHTS_VALUES:
        return False, f"rights_status={rights or 'missing'}"

    channel = row.get("channel", "").strip()
    if channel not in ALLOWED_OFFICIAL_CHANNELS:
        return False, f"unapproved_channel={channel}"

    source_type = row.get("source_type", "").strip()
    target_url = (row.get("enclosure_url") or row.get("source_url") or "").strip()
    parsed = urlparse(target_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "invalid_url"

    if source_type == "podcast_rss":
        if parsed.netloc.lower() not in ALLOWED_RSS_HOSTS:
            return False, f"untrusted_rss_host={parsed.netloc}"
    elif source_type == "youtube":
        if parsed.netloc.lower() not in ALLOWED_YOUTUBE_HOSTS:
            return False, f"untrusted_yt_host={parsed.netloc}"
    else:
        return False, f"unsupported_source_type={source_type}"

    dur_sec = parse_duration_to_seconds(row.get("duration_sec") or row.get("duration"))
    if dur_sec < min_duration_sec:
        return False, f"too_short={dur_sec:.1f}s"

    return True, "ok"


def validate_manifest(manifest_path: Path, min_duration_sec: float = 30.0) -> Dict[str, int]:
    """Validate all rows in source_manifest.csv and update ineligible download statuses."""
    rows = read_manifest(manifest_path)
    stats = {"total": len(rows), "eligible": 0, "blocked_rights": 0, "invalid": 0}

    for row in rows:
        ok, reason = validate_single_row(row, min_duration_sec=min_duration_sec)
        if ok:
            stats["eligible"] += 1
            if row.get("download_status") in {"", "skipped_needs_clearance"}:
                row["download_status"] = "pending"
        else:
            if reason.startswith("rights_status=") or reason.startswith("unapproved_channel="):
                stats["blocked_rights"] += 1
                if row.get("download_status") in {"", "pending"}:
                    row["download_status"] = "skipped_needs_clearance"
            else:
                stats["invalid"] += 1
                if row.get("download_status") in {"", "pending"}:
                    row["download_status"] = f"invalid:{reason}"
            if reason not in row.get("notes", ""):
                row["notes"] = f"{row.get('notes', '')} [val:{reason}]".strip()

    write_manifest(manifest_path, rows)
    logger.info(
        "Validated %d sources -> eligible=%d, blocked_rights=%d, invalid=%d",
        stats["total"],
        stats["eligible"],
        stats["blocked_rights"],
        stats["invalid"],
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate source rights and URLs in source_manifest.csv.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    min_dur = float(cfg["collection"].get("min_duration_sec", 30))
    validate_manifest(manifest_path, min_duration_sec=min_dur)


if __name__ == "__main__":
    main()
