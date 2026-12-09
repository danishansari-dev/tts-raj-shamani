"""Dataset quality metrics, visualizations, and DATASET_REPORT.md generator."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

# Force headless Agg backend so charts render cleanly without a display server.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


def _safe_read_csv(path: Path) -> pd.DataFrame:
    """Read CSV into DataFrame or return empty DataFrame if missing."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def analyze_and_report(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all Phase 5 dataset metrics, save 5 plots, and render research/DATASET_REPORT.md."""
    sns.set_theme(style="whitegrid", palette="deep")
    fig_dir = resolve_path("research/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta_df = _safe_read_csv(resolve_path(cfg["splits"]["metadata_csv"]))
    seg_df = _safe_read_csv(resolve_path("dataset/segments_index.csv"))
    rej_df = _safe_read_csv(resolve_path("dataset/rejected/rejection_log.csv"))
    det_df = _safe_read_csv(resolve_path("dataset/transcripts_detailed.csv"))

    if meta_df.empty:
        raise RuntimeError("metadata.csv is empty; run transcription before dataset analysis.")

    meta_df["duration"] = pd.to_numeric(meta_df["duration"], errors="coerce").fillna(0.0)
    meta_df["source_id"] = meta_df["audio_file"].apply(lambda p: Path(str(p)).parts[-2] if len(Path(str(p)).parts) >= 2 else "unknown")

    # Join accepted acoustic stats (SNR, speaker similarity, sample rate) from segments_index.csv
    if not seg_df.empty:
        seg_df["snr_db"] = pd.to_numeric(seg_df["snr_db"], errors="coerce")
        seg_df["speaker_sim_full"] = pd.to_numeric(seg_df["speaker_sim_full"], errors="coerce")
        seg_df["speaker_sim_min"] = pd.to_numeric(seg_df["speaker_sim_min"], errors="coerce")
        seg_df["sample_rate"] = pd.to_numeric(seg_df["sample_rate"], errors="coerce")
        merged = meta_df.merge(
            seg_df[["audio_file", "sample_rate", "snr_db", "speaker_sim_full", "speaker_sim_min"]],
            on="audio_file",
            how="left",
        )
    else:
        merged = meta_df.copy()
        merged["sample_rate"] = 48000
        merged["snr_db"] = float("nan")
        merged["speaker_sim_full"] = float("nan")
        merged["speaker_sim_min"] = float("nan")

    total_segments = int(len(merged))
    total_dur_sec = float(merged["duration"].sum())
    avg_dur = float(merged["duration"].mean())
    min_dur = float(merged["duration"].min())
    max_dur = float(merged["duration"].max())

    lang_counts = merged["language"].value_counts().to_dict()
    lang_dur_min = (merged.groupby("language")["duration"].sum() / 60.0).round(2).to_dict()
    source_counts = merged["source_id"].value_counts().to_dict()
    source_dur_min = (merged.groupby("source_id")["duration"].sum() / 60.0).round(2).to_dict()
    sr_counts = merged["sample_rate"].fillna(0).astype(int).value_counts().to_dict()
    quality_counts = merged["quality"].value_counts().to_dict()

    total_candidates = int(len(seg_df)) if not seg_df.empty else total_segments
    rejected_count = int(len(rej_df)) if not rej_df.empty else 0
    dup_seg_count = int(rej_df["rejection_reason"].astype(str).str.contains("duplicate_segment").sum()) if not rej_df.empty else 0
    rejected_pct = (100.0 * rejected_count / max(total_candidates, 1))
    dup_pct = (100.0 * dup_seg_count / max(total_candidates, 1))

    non_empty_tx = int((merged["transcript"].astype(str).str.strip().str.len() > 0).sum())
    completeness_pct = 100.0 * non_empty_tx / max(total_segments, 1)

    mean_spk_full = float(merged["speaker_sim_full"].mean()) if "speaker_sim_full" in merged else 0.0
    min_spk_full = float(merged["speaker_sim_full"].min()) if "speaker_sim_full" in merged else 0.0
    mean_snr = float(merged["snr_db"].mean()) if "snr_db" in merged else 0.0

    # --- Visualization 1: Audio duration distribution by source ---
    fig, ax = plt.subplots(figsize=(9, 4.8))
    src_min_series = (merged.groupby("source_id")["duration"].sum() / 60.0).sort_values(ascending=True)
    src_min_series.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title("Clean Speech Duration per Recording Source (Minutes)")
    ax.set_xlabel("Duration (minutes)")
    ax.set_ylabel("Source ID")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_audio_duration_distribution.png", dpi=160)
    plt.close(fig)

    # --- Visualization 2: Language distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    lang_series = pd.Series(lang_counts)
    lang_series.plot(kind="bar", ax=axes[0], color="#0d9488", rot=0)
    axes[0].set_title("Segment Count by Language")
    axes[0].set_ylabel("Segments")
    pd.Series(lang_dur_min).plot(kind="bar", ax=axes[1], color="#7c3aed", rot=0)
    axes[1].set_title("Clean Audio Duration by Language (Minutes)")
    axes[1].set_ylabel("Minutes")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_language_distribution.png", dpi=160)
    plt.close(fig)

    # --- Visualization 3: Segment duration histogram ---
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.histplot(merged["duration"], bins=24, kde=True, ax=ax, color="#ea580c")
    ax.axvline(avg_dur, color="#111827", linestyle="--", label=f"Mean: {avg_dur:.2f}s")
    ax.set_title("Segment Duration Histogram (Target: 3s - 25s)")
    ax.set_xlabel("Segment Duration (s)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "03_segment_duration_histogram.png", dpi=160)
    plt.close(fig)

    # --- Visualization 4: Audio quality & SNR distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    pd.Series(quality_counts).plot(kind="bar", ax=axes[0], color="#16a34a", rot=0)
    axes[0].set_title("Accepted Clip Quality Tiers")
    axes[0].set_ylabel("Segments")
    if merged["snr_db"].notna().any():
        sns.histplot(merged["snr_db"].dropna(), bins=20, ax=axes[1], color="#0284c7")
        axes[1].set_title("Estimated SNR Distribution (dB)")
        axes[1].set_xlabel("SNR (dB)")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_audio_quality_distribution.png", dpi=160)
    plt.close(fig)

    # --- Visualization 5: Recording source segment counts ---
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pd.Series(source_counts).sort_values(ascending=True).plot(kind="barh", ax=ax, color="#4f46e5")
    ax.set_title("Accepted Segments per Recording Source")
    ax.set_xlabel("Number of Segments")
    ax.set_ylabel("Source ID")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_recording_source_distribution.png", dpi=160)
    plt.close(fig)

    splits_dir = resolve_path(cfg["splits"]["splits_dir"])
    split_summary = {}
    for sname in ("train", "validation", "test"):
        sdf = _safe_read_csv(splits_dir / f"{sname}.csv")
        if not sdf.empty:
            sdf["duration"] = pd.to_numeric(sdf["duration"], errors="coerce").fillna(0.0)
            split_summary[sname] = {
                "segments": int(len(sdf)),
                "minutes": round(float(sdf["duration"].sum()) / 60.0, 2),
            }

    rej_reasons = {}
    if not rej_df.empty:
        # Collapse numeric suffixes to root rejection categories
        roots = rej_df["rejection_reason"].astype(str).apply(lambda x: x.split(":")[0])
        rej_reasons = roots.value_counts().to_dict()

    stats = {
        "total_duration_sec": round(total_dur_sec, 2),
        "total_duration_minutes": round(total_dur_sec / 60.0, 2),
        "total_duration_hours": round(total_dur_sec / 3600.0, 3),
        "num_segments": total_segments,
        "avg_duration_sec": round(avg_dur, 2),
        "min_duration_sec": round(min_dur, 2),
        "max_duration_sec": round(max_dur, 2),
        "language_counts": lang_counts,
        "language_minutes": lang_dur_min,
        "source_counts": source_counts,
        "source_minutes": source_dur_min,
        "sample_rates": {str(k): int(v) for k, v in sr_counts.items()},
        "quality_counts": quality_counts,
        "mean_speaker_similarity": round(mean_spk_full, 4),
        "min_speaker_similarity": round(min_spk_full, 4),
        "mean_snr_db": round(mean_snr, 2),
        "transcript_completeness_pct": round(completeness_pct, 2),
        "duplicate_pct": round(dup_pct, 2),
        "rejected_pct": round(rejected_pct, 2),
        "rejection_reasons": rej_reasons,
        "splits": split_summary,
        "review_queue_transcripts": int((det_df["review_status"] == "needs_review").sum()) if not det_df.empty else 0,
    }

    stats_path = resolve_path("experiments/dataset_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    _write_dataset_report(resolve_path("research/DATASET_REPORT.md"), stats)
    logger.info("Dataset analysis complete: %d segments (%.2f min)", total_segments, total_dur_sec / 60.0)
    return stats


def _write_dataset_report(report_path: Path, stats: Dict[str, Any]) -> None:
    """Render research/DATASET_REPORT.md from observed dataset metrics."""
    lines = [
        "# Dataset Quality & Statistical Assessment Report",
        "",
        "**Target Speaker:** Raj Shamani (Authorized Voice Dataset)  ",
        "**Generated Automatically From:** `dataset/metadata.csv`, `dataset/segments_index.csv`, `dataset/rejected/rejection_log.csv`",
        "",
        "---",
        "",
        "## 1. Core Summary Metrics",
        "",
        "| Metric | Observed Value |",
        "|---|---|",
        f"| **Total Clean Speech Duration** | **{stats['total_duration_minutes']} minutes** ({stats['total_duration_hours']} hours) |",
        f"| **Accepted Audio Segments** | **{stats['num_segments']}** |",
        f"| **Average Segment Duration** | {stats['avg_duration_sec']} s |",
        f"| **Minimum Segment Duration** | {stats['min_duration_sec']} s |",
        f"| **Maximum Segment Duration** | {stats['max_duration_sec']} s |",
        f"| **Sample Rates** | `{stats['sample_rates']}` |",
        f"| **Transcript Completeness** | {stats['transcript_completeness_pct']}% |",
        f"| **Mean Speaker Similarity (ECAPA-TDNN)** | {stats['mean_speaker_similarity']} (min: {stats['min_speaker_similarity']}) |",
        f"| **Mean Estimated SNR** | {stats['mean_snr_db']} dB |",
        f"| **Duplicate Segment Percentage** | {stats['duplicate_pct']}% |",
        f"| **Rejected Segment Percentage** | {stats['rejected_pct']}% |",
        f"| **Transcripts Held for Manual Review** | {stats['review_queue_transcripts']} |",
        "",
        "---",
        "",
        "## 2. Language, Quality & Source Breakdown",
        "",
        "### Language Distribution",
        "| Language | Segments | Duration (min) |",
        "|---|---:|---:|",
    ]
    for lang, cnt in stats["language_counts"].items():
        lines.append(f"| {lang} | {cnt} | {stats['language_minutes'].get(lang, 0.0)} |")

    lines.extend(
        [
            "",
            "### Quality Tiers",
            "| Quality Tier | Segments |",
            "|---|---:|",
        ]
    )
    for tier, cnt in stats["quality_counts"].items():
        lines.append(f"| {tier} | {cnt} |")

    lines.extend(
        [
            "",
            "### Recording Source Distribution",
            "| Source ID | Accepted Segments | Clean Duration (min) |",
            "|---|---:|---:|",
        ]
    )
    for sid, cnt in stats["source_counts"].items():
        lines.append(f"| `{sid}` | {cnt} | {stats['source_minutes'].get(sid, 0.0)} |")

    if stats["rejection_reasons"]:
        lines.extend(["", "### Rejection Reason Breakdown", "| Rejection Category | Count |", "|---|---:|"])
        for reason, cnt in stats["rejection_reasons"].items():
            lines.append(f"| `{reason}` | {cnt} |")

    if stats["splits"]:
        lines.extend(
            [
                "",
                "## 3. Session-Grouped Data Splits (Leakage-Free)",
                "",
                "| Split | Segments | Duration (min) |",
                "|---|---:|---:|",
            ]
        )
        for sname, sdata in stats["splits"].items():
            lines.append(f"| `{sname}` | {sdata['segments']} | {sdata['minutes']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Visualizations",
            "",
            "1. ![Audio Duration Distribution](figures/01_audio_duration_distribution.png)",
            "2. ![Language Distribution](figures/02_language_distribution.png)",
            "3. ![Segment Duration Histogram](figures/03_segment_duration_histogram.png)",
            "4. ![Audio Quality Distribution](figures/04_audio_quality_distribution.png)",
            "5. ![Recording Source Distribution](figures/05_recording_source_distribution.png)",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze curated TTS dataset and write DATASET_REPORT.md.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    analyze_and_report(cfg)


if __name__ == "__main__":
    main()
