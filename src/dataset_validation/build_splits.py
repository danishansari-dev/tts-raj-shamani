"""Session-grouped dataset splitting (no leakage) and VoxCPM2 JSONL manifest export."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.transcription.transcribe_segments import METADATA_FIELDS
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def _infer_source_id(audio_file: str) -> str:
    """Extract source_id from `dataset/processed/<source_id>/<segment_id>.wav`."""
    parts = Path(audio_file).parts
    if len(parts) >= 2:
        return parts[-2]
    return Path(audio_file).stem


def split_by_source_session(
    rows: List[Dict[str, str]],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Split rows strictly by recording session (`source_id`) to prevent speaker/mic leakage."""
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        sid = _infer_source_id(row["audio_file"])
        grouped[sid].append(row)

    source_stats = []
    for sid, items in grouped.items():
        total_dur = sum(float(x.get("duration") or 0.0) for x in items)
        langs = {x.get("language", "") for x in items}
        source_stats.append((sid, total_dur, langs, items))

    rng = random.Random(seed)
    rng.shuffle(source_stats)
    # Sort descending by duration for greedy balanced bin assignment across splits.
    source_stats.sort(key=lambda x: x[1], reverse=True)

    total_duration = sum(x[1] for x in source_stats)
    target_val = total_duration * val_ratio
    target_test = total_duration * test_ratio

    train_sids, val_sids, test_sids = [], [], []
    val_dur = 0.0
    test_dur = 0.0

    n_sources = len(source_stats)
    if n_sources < 3:
        # With <3 sources, keep largest in train and allocate remaining if available.
        for i, (sid, _, _, _) in enumerate(source_stats):
            if i == 0:
                train_sids.append(sid)
            elif i == 1:
                val_sids.append(sid)
            else:
                test_sids.append(sid)
    else:
        # Reserve the largest source for train first so train always has the core anchor mass.
        train_sids.append(source_stats[0][0])
        for sid, dur, _, _ in source_stats[1:]:
            if test_dur < target_test and len(test_sids) == 0:
                test_sids.append(sid)
                test_dur += dur
            elif val_dur < target_val and len(val_sids) == 0:
                val_sids.append(sid)
                val_dur += dur
            elif test_dur < target_test and (test_dur / max(target_test, 1e-6)) <= (val_dur / max(target_val, 1e-6)):
                test_sids.append(sid)
                test_dur += dur
            elif val_dur < target_val:
                val_sids.append(sid)
                val_dur += dur
            else:
                train_sids.append(sid)

    train_rows = [r for sid in train_sids for r in grouped[sid]]
    val_rows = [r for sid in val_sids for r in grouped[sid]]
    test_rows = [r for sid in test_sids for r in grouped[sid]]

    # Sanity assertion: zero recording-session overlap between splits.
    assert set(train_sids).isdisjoint(val_sids)
    assert set(train_sids).isdisjoint(test_sids)
    assert set(val_sids).isdisjoint(test_sids)
    return train_rows, val_rows, test_rows


def _to_manifest_relative_audio(audio_file: str, splits_dir: Path) -> str:
    """Convert workspace-relative `dataset/processed/...` to `../processed/...` for portable JSONL."""
    abs_audio = resolve_path(audio_file)
    try:
        rel = abs_audio.relative_to(splits_dir.parent)
        return ("../" + str(rel)).replace("\\", "/")
    except ValueError:
        return str(abs_audio).replace("\\", "/")


def export_voxcpm_jsonl(
    rows: List[Dict[str, str]],
    out_jsonl: Path,
    splits_dir: Path,
    ref_mix_ratio: float = 0.40,
    seed: int = 42,
) -> int:
    """Export VoxCPM2 JSONL manifest with duration fields and optional same-split ref_audio."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rel_paths = [_to_manifest_relative_audio(r["audio_file"], splits_dir) for r in rows]
    durations = [round(float(r["duration"]), 3) for r in rows]

    with out_jsonl.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            entry: Dict[str, Any] = {
                "audio": rel_paths[i],
                "text": row["transcript"],
                "duration": durations[i],
                "dataset_id": 0,
            }
            if ref_mix_ratio > 0 and len(rows) > 1 and rng.random() < ref_mix_ratio:
                # Sample a different clip from the same split as speaker-conditioning context.
                j = i
                while j == i:
                    j = rng.randrange(len(rows))
                entry["ref_audio"] = rel_paths[j]
                entry["ref_duration"] = durations[j]
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return len(rows)


def _write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    """Write split CSV cleanly using exact metadata.csv schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_build_splits(cfg: Dict[str, Any], ref_mix_ratio: float = 0.40) -> Dict[str, int]:
    """Generate session-grouped CSV splits and portable VoxCPM2 JSONL manifests."""
    metadata_path = resolve_path(cfg["splits"]["metadata_csv"])
    splits_dir = resolve_path(cfg["splits"]["splits_dir"])
    val_ratio = float(cfg["splits"].get("val_ratio", 0.10))
    test_ratio = float(cfg["splits"].get("test_ratio", 0.10))
    seed = int(cfg["splits"].get("random_seed", 42))

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows found in {metadata_path}")

    train_rows, val_rows, test_rows = split_by_source_session(
        rows, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    _write_csv(splits_dir / "train.csv", train_rows)
    _write_csv(splits_dir / "validation.csv", val_rows)
    _write_csv(splits_dir / "test.csv", test_rows)

    export_voxcpm_jsonl(train_rows, splits_dir / "voxcpm_train.jsonl", splits_dir, ref_mix_ratio=ref_mix_ratio, seed=seed)
    export_voxcpm_jsonl(val_rows, splits_dir / "voxcpm_val.jsonl", splits_dir, ref_mix_ratio=0.0, seed=seed)
    export_voxcpm_jsonl(test_rows, splits_dir / "voxcpm_test.jsonl", splits_dir, ref_mix_ratio=0.0, seed=seed)

    summary = {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)}
    logger.info("Built leakage-free session splits -> %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build session-grouped train/val/test splits and VoxCPM JSONLs.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--ref-mix-ratio", type=float, default=0.40)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_build_splits(cfg, ref_mix_ratio=args.ref_mix_ratio)


if __name__ == "__main__":
    main()
