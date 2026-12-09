"""Interactive/CLI manual transcript review and approval tool for low-confidence segments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from src.transcription.transcribe_segments import DETAILED_FIELDS, export_metadata_and_review_queue
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def apply_manual_review_decisions(
    detailed_path: Path,
    metadata_path: Path,
    review_queue_path: Path,
    decisions_csv: Path,
) -> Dict[str, int]:
    """Merge verified human edits from a reviewed CSV into transcripts_detailed.csv and metadata.csv."""
    with detailed_path.open("r", encoding="utf-8", newline="") as handle:
        detailed = {row["segment_id"]: row for row in csv.DictReader(handle)}

    updated = 0
    with decisions_csv.open("r", encoding="utf-8", newline="") as handle:
        for dec in csv.DictReader(handle):
            sid = dec.get("segment_id", "").strip()
            if sid not in detailed:
                continue
            status = dec.get("review_status", "").strip()
            if status in {"approved", "rejected"}:
                detailed[sid]["review_status"] = status
                if dec.get("transcript", "").strip():
                    detailed[sid]["transcript"] = dec["transcript"].strip()
                if dec.get("language", "").strip():
                    detailed[sid]["language"] = dec["language"].strip()
                updated += 1

    rows = list(detailed.values())
    with detailed_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAILED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = export_metadata_and_review_queue(rows, metadata_path, review_queue_path)
    logger.info("Applied %d manual review updates -> %s", updated, counts)
    return counts


def print_review_summary(review_queue_path: Path, top_n: int = 15) -> None:
    """Display the lowest-confidence segments prioritized for human verification."""
    if not review_queue_path.exists():
        logger.info("No transcript review queue found at %s", review_queue_path)
        return
    with review_queue_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    print(f"Total segments awaiting manual review: {len(rows)}")
    for row in rows[:top_n]:
        print(
            f"- {row['segment_id']} | lang={row['language']} | logprob={row['avg_logprob']} "
            f"| word_p={row['mean_word_prob']} | flags={row['flag_reasons']}\n"
            f"  audio={row['audio_file']}\n  text={row['transcript']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or apply manual transcript review decisions.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--apply-csv", default=None, help="CSV with human-verified transcript edits.")
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    detailed_path = resolve_path("dataset/transcripts_detailed.csv")
    metadata_path = resolve_path(cfg["splits"]["metadata_csv"])
    review_path = resolve_path("dataset/transcript_review_queue.csv")

    if args.apply_csv:
        apply_manual_review_decisions(detailed_path, metadata_path, review_path, Path(args.apply_csv))
    else:
        print_review_summary(review_path, top_n=args.top_n)


if __name__ == "__main__":
    main()
