"""Authorized source discovery across Raj Shamani's official podcast RSS and verified channels."""

from __future__ import annotations

import argparse
import re
import socket
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import requests
import urllib3.util.connection as urllib3_cn

from src.data_collection.manifest_schema import (
    format_duration_hms,
    parse_duration_to_seconds,
    read_manifest,
    write_manifest,
)
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)

# Official Figuring Out podcast RSS feed (publicly syndicated via Spotify for Creators / Anchor).
OFFICIAL_PODCAST_RSS_URL = "https://anchor.fm/s/f5347ab0/podcast/rss"

# Browser-verified catalog from Raj Shamani's official YouTube channels and public appearances.
# Third-party channels (TEDx Talks, Sandeep Maheshwari, India Today) are explicitly flagged
# `needs_third_party_clearance` so they are never downloaded without separate rights clearance.
CURATED_WEB_DISCOVERY: List[Dict[str, str]] = [
    {
        "source_id": "YT_hcvmq-hcDIE",
        "video_title": "Top 10 Rules To Win In 2025, Develop A Winner Mindset & Change Your Life | FO297 Raj Shamani",
        "source_url": "https://www.youtube.com/watch?v=hcvmq-hcDIE",
        "duration": "00:33:06",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "high_studio",
        "other_speakers": "No",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "Solo studio episode FO297; mirrored in official RSS (prefer RSS master if matched).",
    },
    {
        "source_id": "YT_KDdiQqyeza4",
        "video_title": "Win 2024 With My Top 24 Hacks For New Year, Relationship, Money & Health | FO 153 | Raj Shamani",
        "source_url": "https://www.youtube.com/watch?v=KDdiQqyeza4",
        "duration": "00:38:21",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "high_studio",
        "other_speakers": "No",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "Solo studio episode FO153; mirrored in official RSS (prefer RSS master if matched).",
    },
    {
        "source_id": "YT_ebErT7d4mi8",
        "video_title": "7 Types of People you should stay away from | Raj Shamani",
        "source_url": "https://www.youtube.com/watch?v=ebErT7d4mi8",
        "duration": "00:16:34",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "high_studio",
        "other_speakers": "No",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "Solo educational monologue on official channel.",
    },
    {
        "source_id": "YT_NVtP0_3MUzQ",
        "video_title": "7 ways to BECOME RICH now | Raj Shamani | How to start earning in college",
        "source_url": "https://www.youtube.com/watch?v=NVtP0_3MUzQ",
        "duration": "00:17:00",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "high_studio",
        "other_speakers": "No",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "Solo educational monologue on official channel.",
    },
    {
        "source_id": "YT_57no6-7bK_8",
        "video_title": "My Public Speaking Journey | Figuring Out with Raj Shamani",
        "source_url": "https://www.youtube.com/watch?v=57no6-7bK_8",
        "duration": "00:07:49",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "medium_to_high",
        "other_speakers": "No",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "Has YouTube auto-dubbed track; extractor must select original audio track only.",
    },
    {
        "source_id": "YT_Jlq0-9NbCRU",
        "video_title": "7 Steps to Become a Millionaire From Scratch | How to Become a Millionaire in Your 20s",
        "source_url": "https://www.youtube.com/watch?v=Jlq0-9NbCRU",
        "duration": "00:14:30",
        "language": "English",
        "speaker": "Raj Shamani",
        "recording_quality": "high_studio",
        "other_speakers": "Unknown",
        "rights_status": "authorized_written_permission",
        "source_type": "youtube",
        "channel": "Raj Shamani (@rajshamani)",
        "notes": "English educational video on official channel; run diarization to verify solo.",
    },
    {
        "source_id": "YT_Mv1TSuZGmSc",
        "video_title": "To succeed, Build Opportunities '24/7/365' | Raj Shamani | TEDxPIMR",
        "source_url": "https://www.youtube.com/watch?v=Mv1TSuZGmSc",
        "duration": "00:11:16",
        "language": "English",
        "speaker": "Raj Shamani",
        "recording_quality": "stage_talk",
        "other_speakers": "No",
        "rights_status": "needs_third_party_clearance",
        "source_type": "youtube",
        "channel": "TEDx Talks",
        "notes": "Published on TEDx Talks channel; skip download until third-party permission confirmed.",
    },
    {
        "source_id": "YT_FWmsPUbo0J0",
        "video_title": "How to get a TEDx Talk? You can get yours the way I got mine. | Raj Shamani | TEDxBabsonCollege",
        "source_url": "https://www.youtube.com/watch?v=FWmsPUbo0J0",
        "duration": "00:10:36",
        "language": "English",
        "speaker": "Raj Shamani",
        "recording_quality": "stage_talk",
        "other_speakers": "No",
        "rights_status": "needs_third_party_clearance",
        "source_type": "youtube",
        "channel": "TEDx Talks",
        "notes": "Published on TEDx Talks channel; skip download until third-party permission confirmed.",
    },
    {
        "source_id": "YT_ZhR-CS0SndM",
        "video_title": "Thriving instead of just Surviving | Raj Shamani | TEDxIIMRanchi",
        "source_url": "https://www.youtube.com/watch?v=ZhR-CS0SndM",
        "duration": "00:10:50",
        "language": "English",
        "speaker": "Raj Shamani",
        "recording_quality": "stage_talk",
        "other_speakers": "No",
        "rights_status": "needs_third_party_clearance",
        "source_type": "youtube",
        "channel": "TEDx Talks",
        "notes": "Published on TEDx Talks channel; skip download until third-party permission confirmed.",
    },
    {
        "source_id": "YT_T07GjYNkxrk",
        "video_title": "Think Big Ft. Raj Shamani | Sandeep Maheshwari | Hindi",
        "source_url": "https://www.youtube.com/watch?v=T07GjYNkxrk",
        "duration": "00:26:00",
        "language": "Hindi",
        "speaker": "Raj Shamani",
        "recording_quality": "stage_qa",
        "other_speakers": "Yes",
        "rights_status": "needs_third_party_clearance",
        "source_type": "youtube",
        "channel": "Sandeep Maheshwari",
        "notes": "Third-party channel; skip download unless cleared.",
    },
    {
        "source_id": "YT_bwkB7t9PJuw",
        "video_title": "Masterclass With Raj Shamani | Dream Big, Think Bigger | India Today",
        "source_url": "https://www.youtube.com/watch?v=bwkB7t9PJuw",
        "duration": "01:05:00",
        "language": "Hinglish",
        "speaker": "Raj Shamani",
        "recording_quality": "stage_qa",
        "other_speakers": "Yes",
        "rights_status": "needs_third_party_clearance",
        "source_type": "youtube",
        "channel": "India Today",
        "notes": "Third-party channel; skip download unless cleared.",
    },
]

# Known multi-speaker markers in Figuring Out podcast titles.
GUEST_TITLE_PATTERNS = (
    r"\bft\.?\b",
    r"\bfeat\.?\b",
    r"\bwith\b",
    r"\bon\s+figuring\s+out\b",
    r"\bby\s+[A-Z]",
    r"\bpodcaster\b",
    r"\bex-?cia\b",
    r"\bceo\b",
    r"\bfounder\b",
    r"\bminister\b",
)

# Verified solo episodes from Raj Shamani's Figuring Out podcast feed (inspected via RSS & browser).
KNOWN_SOLO_PATTERNS = (
    r"\bsolo\s+podcast\b",
    r"\bfo\s*297\b",
    r"\bfo\s*153\b",
    r"\bhow i learnt to speak in english\b",
    r"\bhighest paid speakers in india\b",
    r"\bwhy i started this podcast\b",
    r"\btuesdaytrendswithraj\b",
    r"\bep\.?\s*#?\s*0*(?:1|3|4|5|6|7|8|10|20|22|23|24|25|26|27|28|29|30|31|32|33)\b",
    r"\b3 ways to make money\b",
    r"\bbecome super successful\b",
    r"\bit all starts with the dream\b",
    r"\bfree way to 10x\b",
    r"\bconsumer or a producer\b",
    r"\b3 simple steps to come up\b",
    r"\bwhat is our problem\b",
    r"\b3 questions to ask yourself\b",
    r"\bbiggest business opportunity for indians\b",
    r"\b10 easy beginner steps to start exporting\b",
    r"\bwhy you are not rich\b",
    r"\binfluence mass\b",
    r"\bcompetition or collaboration\b",
    r"\bfuture of influencers\b",
    r"\byou don't need talent\b",
    r"\b3 reasons this can become\b",
    r"\bhow to thrive your business\b",
    r"\bself realising my flaws\b",
    r"\bwhy do we humans seek validation\b",
    r"\bfollow up can change your game\b",
)


def _force_ipv4() -> None:
    """Force IPv4 resolution in requests/urllib3 to avoid broken IPv6 routes on Windows."""
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def infer_language(title: str, description: str) -> str:
    """Heuristically classify podcast episode language from title and description."""
    text = f"{title} {description}".lower()
    # Devanagari Unicode range check
    if re.search(r"[\u0900-\u097F]", text):
        return "Hinglish" if re.search(r"[a-z]{3,}", text) else "Hindi"
    hindi_markers = (
        "hindi",
        "hinglish",
        "vikas divyakirti",
        "khan sir",
        "bihar",
        "aajwithraj",
        "kaise",
        "kya",
    )
    english_guest_markers = (
        "sam altman",
        "mel robbins",
        "bill gates",
        "andrew huberman",
        "vijay mallya",
        "gita gopinath",
        "ex-cia",
        "tracy walder",
        "roger love",
        "joe hudson",
        "english",
        "mariana van zeller",
        "daniel amen",
    )
    if any(k in text for k in english_guest_markers):
        return "English"
    if any(k in text for k in hindi_markers):
        return "Hinglish"
    # Most Indian Figuring Out episodes mix English and Hindi unless tagged otherwise.
    return "Hinglish"


def infer_other_speakers(title: str, description: str) -> str:
    """Conservatively classify whether an episode contains other speakers."""
    t_low = title.lower()
    d_low = description.lower()
    if any(re.search(pat, t_low) for pat in KNOWN_SOLO_PATTERNS):
        return "No"
    if "|" in title and not any(re.search(pat, t_low) for pat in KNOWN_SOLO_PATTERNS):
        # Almost all modern FO episodes use "Topic | Guest Name | FOxxx Raj Shamani".
        return "Yes"
    if any(re.search(pat, t_low) for pat in GUEST_TITLE_PATTERNS):
        return "Yes"
    if "guest" in d_low or "in conversation with" in d_low or "joined by" in d_low:
        return "Yes"
    return "Unknown"


def extract_rss_episode_id(item: ET.Element, idx: int) -> str:
    """Build a stable, deterministic source_id for an RSS item."""
    title = item.findtext("title") or ""
    fo_match = re.search(r"\bFO\s*0*(\d+)\b", title, re.IGNORECASE)
    if fo_match:
        return f"RSS_FO{int(fo_match.group(1)):03d}"
    ep_match = re.search(r"#?\bEp\.?\s*#?\s*0*(\d+)\b", title, re.IGNORECASE)
    if ep_match:
        return f"RSS_EP{int(ep_match.group(1)):03d}"
    guid = (item.findtext("guid") or "").strip()
    if guid:
        tail = re.sub(r"[^A-Za-z0-9_-]", "", guid.split("/")[-1])[:16]
        if tail:
            return f"RSS_{tail}"
    return f"RSS_ITEM_{idx:04d}"


def fetch_rss_xml(rss_url: str, cache_path: Path, refresh: bool = False) -> Path:
    """Download and cache the official podcast RSS XML feed."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh and cache_path.stat().st_size > 1000:
        logger.info("Using cached RSS XML: %s", cache_path)
        return cache_path
    _force_ipv4()
    logger.info("Fetching official RSS feed: %s", rss_url)
    resp = requests.get(rss_url, timeout=30, headers={"User-Agent": "RajShamaniTTS-Collector/1.0"})
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    return cache_path


def parse_podcast_rss(xml_path: Path, max_episodes: Optional[int] = None) -> List[Dict[str, str]]:
    """Parse Figuring Out podcast RSS items into canonical source manifest rows."""
    tree = ET.parse(xml_path)
    channel = tree.getroot().find("channel")
    if channel is None:
        raise ValueError(f"Invalid RSS feed in {xml_path}: missing <channel>")

    itunes_ns = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
    rows: List[Dict[str, str]] = []
    seen_ids: set[str] = set()

    items = channel.findall("item")
    if max_episodes is not None:
        items = items[:max_episodes]

    for idx, item in enumerate(items):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or OFFICIAL_PODCAST_RSS_URL).strip()
        desc = (item.findtext("description") or "").strip()
        raw_dur = item.findtext(f"{itunes_ns}duration") or "0"
        dur_sec = parse_duration_to_seconds(raw_dur)
        enc = item.find("enclosure")
        enc_url = enc.attrib.get("url", "").strip() if enc is not None else ""
        if not enc_url:
            continue

        source_id = extract_rss_episode_id(item, idx)
        if source_id in seen_ids:
            source_id = f"{source_id}_{idx:03d}"
        seen_ids.add(source_id)

        other_speakers = infer_other_speakers(title, desc)
        language = infer_language(title, desc)
        # Early podcast episodes (2020-2021) vary slightly in room mic quality vs 2023+ studio mics.
        quality = "high_studio" if dur_sec >= 1200 and "FO" in source_id else "medium_to_high"

        rows.append(
            {
                "source_id": source_id,
                "video_title": title,
                "source_url": link,
                "duration": format_duration_hms(dur_sec),
                "language": language,
                "speaker": "Raj Shamani",
                "recording_quality": quality,
                "other_speakers": other_speakers,
                "download_status": "pending",
                "rights_status": "authorized_written_permission",
                "source_type": "podcast_rss",
                "channel": "Figuring Out with Raj Shamani (Official RSS)",
                "enclosure_url": enc_url,
                "duration_sec": f"{dur_sec:.1f}",
                "sample_rate": "",
                "local_raw_path": "",
                "local_wav_path": "",
                "sha256": "",
                "duplicate_of": "",
                "notes": f"Official RSS enclosure; solo_status={other_speakers}",
            }
        )
    return rows


def discover_all_sources(
    manifest_path: Path,
    rss_cache_path: Path,
    refresh_rss: bool = False,
    rss_limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Discover RSS + browser-curated sources, preserving existing download/checksum state."""
    existing_by_id = {r["source_id"]: r for r in read_manifest(manifest_path)}

    xml_path = fetch_rss_xml(OFFICIAL_PODCAST_RSS_URL, rss_cache_path, refresh=refresh_rss)
    rss_rows = parse_podcast_rss(xml_path, max_episodes=rss_limit)

    combined: List[Dict[str, str]] = []
    # Prioritize solo RSS episodes at the top of the manifest so pipeline validation picks them up first.
    rss_solo = [r for r in rss_rows if r["other_speakers"] == "No"]
    rss_other = [r for r in rss_rows if r["other_speakers"] != "No"]

    for row in rss_solo + CURATED_WEB_DISCOVERY + rss_other:
        sid = row["source_id"]
        if sid in existing_by_id:
            prev = existing_by_id[sid]
            for preserve_key in (
                "download_status",
                "sample_rate",
                "local_raw_path",
                "local_wav_path",
                "sha256",
                "duplicate_of",
            ):
                if prev.get(preserve_key):
                    row[preserve_key] = prev[preserve_key]
        else:
            row.setdefault("download_status", "pending")
        # Enforce default status for non-authorized third-party channels
        if row["rights_status"] != "authorized_written_permission" and not row.get("download_status"):
            row["download_status"] = "skipped_needs_clearance"
        combined.append(row)

    write_manifest(manifest_path, combined)
    logger.info(
        "Discovered %d total sources (%d solo RSS, %d curated web, %d multi/unknown RSS).",
        len(combined),
        len(rss_solo),
        len(CURATED_WEB_DISCOVERY),
        len(rss_other),
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover authorized Raj Shamani recordings.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--refresh-rss", action="store_true")
    parser.add_argument("--rss-limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    manifest_path = resolve_path(cfg["collection"]["manifest_path"])
    rss_cache = resolve_path(cfg["collection"]["raw_dir"]) / "_cache" / "figuring_out_rss.xml"
    discover_all_sources(
        manifest_path=manifest_path,
        rss_cache_path=rss_cache,
        refresh_rss=args.refresh_rss,
        rss_limit=args.rss_limit,
    )


if __name__ == "__main__":
    main()
