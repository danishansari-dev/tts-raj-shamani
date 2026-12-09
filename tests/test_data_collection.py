"""Unit tests for source discovery, rights validation, and duplicate detection."""

from __future__ import annotations

from pathlib import Path

from src.data_collection.detect_duplicates import detect_manifest_duplicates
from src.data_collection.download_audio import select_original_youtube_audio_format
from src.data_collection.manifest_schema import parse_duration_to_seconds, read_manifest, write_manifest
from src.data_collection.validate_sources import validate_manifest, validate_single_row


def test_duration_parsing():
    assert parse_duration_to_seconds("01:02:03") == 3723.0
    assert parse_duration_to_seconds("15:30") == 930.0
    assert parse_duration_to_seconds("45") == 45.0


def test_rights_validation_blocks_third_party():
    ok_row = {
        "source_id": "RSS_FO297",
        "rights_status": "authorized_written_permission",
        "channel": "Figuring Out with Raj Shamani (Official RSS)",
        "source_type": "podcast_rss",
        "enclosure_url": "https://anchor.fm/s/f5347ab0/podcast/play/96448003/test.mp3",
        "duration_sec": "1985",
    }
    ok, reason = validate_single_row(ok_row)
    assert ok and reason == "ok"

    blocked_row = {
        "source_id": "YT_TEDX",
        "rights_status": "needs_third_party_clearance",
        "channel": "TEDx Talks",
        "source_type": "youtube",
        "source_url": "https://www.youtube.com/watch?v=Mv1TSuZGmSc",
        "duration_sec": "676",
    }
    ok2, reason2 = validate_single_row(blocked_row)
    assert not ok2
    assert "rights_status" in reason2


def test_reject_auto_dubbed_youtube_audio():
    info = {
        "formats": [
            {"format_id": "140-d", "vcodec": "none", "acodec": "mp4a", "abr": 128, "format_note": "English (auto-dubbed)"},
            {"format_id": "251", "vcodec": "none", "acodec": "opus", "abr": 110, "format_note": "original"},
        ]
    }
    assert select_original_youtube_audio_format(info) == "251"


def test_manifest_roundtrip_and_mirror_dedup(tmp_path: Path):
    manifest = tmp_path / "source_manifest.csv"
    write_manifest(
        manifest,
        [
            {
                "source_id": "RSS_FO297",
                "video_title": "Top 10 Rules To Win In 2025 | FO297 Raj Shamani",
                "source_url": "https://podcasters.spotify.com/ep",
                "duration": "00:33:05",
                "language": "Hinglish",
                "speaker": "Raj Shamani",
                "recording_quality": "high_studio",
                "other_speakers": "No",
                "download_status": "pending",
                "rights_status": "authorized_written_permission",
                "source_type": "podcast_rss",
                "channel": "Figuring Out with Raj Shamani (Official RSS)",
                "enclosure_url": "https://anchor.fm/s/f5347ab0/podcast/play/96448003/test.mp3",
                "duration_sec": "1985",
            },
            {
                "source_id": "YT_hcvmq-hcDIE",
                "video_title": "Top 10 Rules To Win In 2025 | FO297 Raj Shamani",
                "source_url": "https://www.youtube.com/watch?v=hcvmq-hcDIE",
                "duration": "00:33:06",
                "language": "Hinglish",
                "speaker": "Raj Shamani",
                "recording_quality": "high_studio",
                "other_speakers": "No",
                "download_status": "pending",
                "rights_status": "authorized_written_permission",
                "source_type": "youtube",
                "channel": "Raj Shamani (@rajshamani)",
                "duration_sec": "1986",
            },
        ],
    )
    validate_manifest(manifest)
    stats = detect_manifest_duplicates(manifest)
    assert stats["episode_mirrors"] == 1
    rows = read_manifest(manifest)
    yt_row = next(r for r in rows if r["source_id"] == "YT_hcvmq-hcDIE")
    assert yt_row["duplicate_of"] == "RSS_FO297"
    assert yt_row["download_status"] == "skipped_duplicate"
