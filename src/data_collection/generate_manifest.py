"""End-to-end collection manifest generator and summary report builder."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from src.data_collection.detect_duplicates import detect_manifest_duplicates
from src.data_collection.discover_sources import discover_all_sources
from src.data_collection.manifest_schema import parse_duration_to_seconds, read_manifest
from src.data_collection.validate_sources import validate_manifest
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def build_collection_report(manifest_path: Path, report_json_path: Path) -> Dict[str, Any]:
    """Summarize source manifest provenance, authorization, languages, and download status."""
    rows = read_manifest(manifest_path)
    status_counts = Counter(r.get("download_status", "unknown") for r in rows)
    rights_counts = Counter(r.get("rights_status", "unknown") for r in rows)
    lang_counts = Counter(r.get("language", "unknown") for r in rows)
    speaker_counts = Counter(r.get("other_speakers", "unknown") for r in rows)

    total_catalog_sec = sum(parse_duration_to_seconds(r.get("duration_sec") or r.get("duration")) for r in rows)
    downloaded_sec = sum(
        parse_duration_to_seconds(r.get("duration_sec") or r.get("duration"))
        for r in rows
        if r.get("download_status") == "downloaded" and not r.get("duplicate_of")
    )

    report = {
        "total_sources": len(rows),
        "total_catalog_hours": round(total_catalog_sec / 3600.0, 2),
        "downloaded_hours": round(downloaded_sec / 3600.0, 2),
        "download_status_counts": dict(status_counts),
        "rights_status_counts": dict(rights_counts),
        "language_counts": dict(lang_counts),
        "other_speakers_counts": dict(speaker_counts),
        "duplicate_count": sum(1 for r in rows if r.get("duplicate_of")),
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Manifest report saved to %s (sources=%d, downloaded=%.2fh / catalog=%.2fh)",
        report_json_path,
        report["total_sources"],
        report["downloaded_hours"],
        report["total_catalog_hours"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run discovery, validation, dedupe, and report generation.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--refresh-rss", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    raw_dir = resolve_path(cfg["collection"]["raw_dir"])
    rss_cache = raw_dir / "_cache" / "figuring_out_rss.xml"
    min_dur = float(cfg["collection"].get("min_duration_sec", 30))

    discover_all_sources(manifest_path, rss_cache, refresh_rss=args.refresh_rss)
    validate_manifest(manifest_path, min_duration_sec=min_dur)
    detect_manifest_duplicates(manifest_path)
    build_collection_report(manifest_path, resolve_path("experiments/collection_report.json"))


if __name__ == "__main__":
    main()
