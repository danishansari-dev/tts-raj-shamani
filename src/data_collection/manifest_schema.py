"""Canonical schema and atomic I/O helpers for `dataset/source_manifest.csv`."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

# Exact 10 fields required by the specification first, followed by provenance metadata.
MANIFEST_FIELDS: List[str] = [
    "source_id",
    "video_title",
    "source_url",
    "duration",
    "language",
    "speaker",
    "recording_quality",
    "other_speakers",
    "download_status",
    "rights_status",
    "source_type",
    "channel",
    "enclosure_url",
    "duration_sec",
    "sample_rate",
    "local_raw_path",
    "local_wav_path",
    "sha256",
    "duplicate_of",
    "notes",
]

AUTHORIZED_RIGHTS_VALUES = {"authorized_written_permission"}
BLOCKED_RIGHTS_VALUES = {"needs_third_party_clearance", "unverified", "rejected"}


def format_duration_hms(seconds: float) -> str:
    """Format duration in seconds into HH:MM:SS string for manifest readability."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def parse_duration_to_seconds(raw: str | int | float | None) -> float:
    """Parse HH:MM:SS, MM:SS, or raw second strings into float seconds."""
    if raw is None:
        return 0.0
    text = str(raw).strip()
    if not text:
        return 0.0
    if ":" not in text:
        try:
            return float(text)
        except ValueError:
            return 0.0
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def normalize_row(row: Dict[str, str]) -> Dict[str, str]:
    """Ensure every manifest row contains all canonical fields as strings."""
    return {field: str(row.get(field, "") or "") for field in MANIFEST_FIELDS}


def read_manifest(path: Path) -> List[Dict[str, str]]:
    """Read source_manifest.csv safely, returning an empty list if absent."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [normalize_row(row) for row in reader]


def write_manifest(path: Path, rows: List[Dict[str, str]]) -> None:
    """Write source_manifest.csv atomically via temporary file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(normalize_row(row))
    tmp_path.replace(path)
