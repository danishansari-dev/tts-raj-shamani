"""Automatic speech transcription, word alignment, and Hinglish confidence flagging."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
from faster_whisper import WhisperModel

from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)

DETAILED_FIELDS = [
    "segment_id",
    "source_id",
    "audio_file",
    "transcript",
    "language",
    "detected_lang",
    "lang_prob",
    "speaker",
    "duration",
    "quality",
    "avg_logprob",
    "mean_word_prob",
    "min_word_prob",
    "compression_ratio",
    "no_speech_prob",
    "words_per_sec",
    "review_status",
    "review_priority",
    "flag_reasons",
    "word_timestamps",
]

METADATA_FIELDS = ["audio_file", "transcript", "language", "speaker", "duration", "quality"]


def classify_transcript_language(text: str, detected_lang: str) -> str:
    """Classify spoken segment into Hindi, English, or Hinglish without guessing replacements."""
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    latin_words = re.findall(r"\b[A-Za-z]{2,}\b", text)
    if has_devanagari and len(latin_words) >= 1:
        return "Hinglish"
    if has_devanagari:
        return "Hindi"
    if detected_lang == "hi":
        # Romanized Hindi transcribed under hi code is Hinglish/Hindi.
        return "Hinglish" if latin_words else "Hindi"
    if detected_lang == "en":
        return "English"
    return detected_lang or "Unknown"


def evaluate_transcript_confidence(
    text: str,
    duration_sec: float,
    avg_logprob: float,
    mean_word_prob: float,
    compression_ratio: float,
    no_speech_prob: float,
    conf_threshold: float = -0.45,
) -> Tuple[str, float, List[str]]:
    """Flag potential ASR hallucinations, low-confidence segments, and rate anomalies."""
    flags: List[str] = []
    words = text.strip().split()
    wps = len(words) / max(duration_sec, 0.1)

    if not text.strip():
        flags.append("empty_transcript")
    if avg_logprob < conf_threshold:
        flags.append(f"low_avg_logprob:{avg_logprob:.2f}")
    if mean_word_prob < 0.65:
        flags.append(f"low_word_prob:{mean_word_prob:.2f}")
    if compression_ratio > 2.4:
        flags.append(f"high_compression:{compression_ratio:.2f}")
    if no_speech_prob > 0.50:
        flags.append(f"high_no_speech:{no_speech_prob:.2f}")
    if words and (wps < 0.6 or wps > 5.8):
        flags.append(f"abnormal_wps:{wps:.2f}")

    # Lower review_priority value means higher urgency for manual inspection.
    priority_score = round(avg_logprob + mean_word_prob - (0.3 * len(flags)), 4)

    if any(f.startswith(("empty", "high_compression")) for f in flags) or no_speech_prob > 0.65:
        return "rejected", priority_score, flags
    if flags:
        return "needs_review", priority_score, flags
    return "approved", priority_score, []


def _read_segments_index(path: Path) -> List[Dict[str, str]]:
    """Load Phase 3 segments_index.csv."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def transcribe_accepted_segments(
    cfg: Dict[str, Any],
    max_segments: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, int]:
    """Transcribe accepted audio clips using Faster-Whisper with word timestamps and review queues."""
    setup_project_env()
    t_cfg = cfg["transcription"]
    model_size = str(t_cfg.get("model_size", "large-v3"))
    compute_type = str(t_cfg.get("compute_type", "int8"))
    beam_size = int(t_cfg.get("beam_size", 2))
    raw_temp = t_cfg.get("temperature", [0.0, 0.2])
    temperature = [float(t) for t in raw_temp] if isinstance(raw_temp, (list, tuple)) else float(raw_temp)
    conf_thresh = float(t_cfg.get("review_confidence_threshold", -0.45))

    index_path = resolve_path("dataset/segments_index.csv")
    detailed_path = resolve_path("dataset/transcripts_detailed.csv")
    metadata_path = resolve_path(cfg["splits"]["metadata_csv"])
    review_path = resolve_path("dataset/transcript_review_queue.csv")

    rows = [r for r in _read_segments_index(index_path) if r.get("status") == "accepted"]
    if max_segments is not None:
        rows = rows[:max_segments]

    existing_by_seg: Dict[str, Dict[str, str]] = {}
    if resume and detailed_path.exists():
        with detailed_path.open("r", encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                existing_by_seg[item["segment_id"]] = item

    pending = [r for r in rows if r["segment_id"] not in existing_by_seg]
    logger.info(
        "Transcription target: %d accepted segments (%d cached, %d pending) using faster-whisper '%s' (%s).",
        len(rows),
        len(rows) - len(pending),
        len(pending),
        model_size,
        compute_type,
    )

    model: Optional[WhisperModel] = None
    if pending:
        model_cache = resolve_path(".cache/whisper")
        model_cache.mkdir(parents=True, exist_ok=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        active_compute = "float16" if device == "cuda" else compute_type
        logger.info("Loading Whisper '%s' on device=%s (%s)", model_size, device, active_compute)
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=active_compute,
            download_root=str(model_cache),
        )

    detailed_rows: List[Dict[str, str]] = list(existing_by_seg.values())
    for idx, row in enumerate(pending, start=1):
        audio_abs = resolve_path(row["audio_file"])
        dur_sec = float(row.get("duration_sec") or 0.0)
        wav, sr = sf.read(str(audio_abs), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sr != 16000:
            wav = soxr.resample(wav, sr, 16000).astype(np.float32)

        segments_gen, info = model.transcribe(
            wav,
            language=None,  # Auto-detect per clip for English vs Hindi/Hinglish
            beam_size=beam_size,
            temperature=temperature,
            word_timestamps=True,
            vad_filter=False,  # Clips are already VAD-segmented and edge-trimmed
            condition_on_previous_text=False,
        )
        segs = list(segments_gen)
        text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()

        if segs:
            total_seg_dur = sum(max(0.05, float(s.end) - float(s.start)) for s in segs)
            avg_lp = sum(float(s.avg_logprob) * max(0.05, float(s.end) - float(s.start)) for s in segs) / total_seg_dur
            comp_ratio = max(float(s.compression_ratio) for s in segs)
            no_sp_prob = sum(float(s.no_speech_prob) * max(0.05, float(s.end) - float(s.start)) for s in segs) / total_seg_dur
        else:
            avg_lp, comp_ratio, no_sp_prob = -5.0, 1.0, 1.0

        words_meta = []
        word_probs: List[float] = []
        for s in segs:
            for w in getattr(s, "words", None) or []:
                prob = float(getattr(w, "probability", 1.0))
                word_probs.append(prob)
                words_meta.append(
                    {"w": w.word.strip(), "s": round(float(w.start), 2), "e": round(float(w.end), 2), "p": round(prob, 3)}
                )

        mean_wp = sum(word_probs) / len(word_probs) if word_probs else 0.0
        min_wp = min(word_probs) if word_probs else 0.0
        wps = len(text.split()) / max(dur_sec, 0.1)

        lang_label = classify_transcript_language(text, info.language)
        review_status, priority, flags = evaluate_transcript_confidence(
            text=text,
            duration_sec=dur_sec,
            avg_logprob=avg_lp,
            mean_word_prob=mean_wp,
            compression_ratio=comp_ratio,
            no_speech_prob=no_sp_prob,
            conf_threshold=conf_thresh,
        )

        detailed_rows.append(
            {
                "segment_id": row["segment_id"],
                "source_id": row["source_id"],
                "audio_file": row["audio_file"],
                "transcript": text,
                "language": lang_label,
                "detected_lang": str(info.language),
                "lang_prob": f"{float(info.language_probability):.3f}",
                "speaker": "Raj Shamani",
                "duration": row["duration_sec"],
                "quality": row["quality"],
                "avg_logprob": f"{avg_lp:.4f}",
                "mean_word_prob": f"{mean_wp:.4f}",
                "min_word_prob": f"{min_wp:.4f}",
                "compression_ratio": f"{comp_ratio:.3f}",
                "no_speech_prob": f"{no_sp_prob:.3f}",
                "words_per_sec": f"{wps:.2f}",
                "review_status": review_status,
                "review_priority": f"{priority:.4f}",
                "flag_reasons": ";".join(flags),
                "word_timestamps": json.dumps(words_meta, ensure_ascii=False),
            }
        )

        if idx % 20 == 0 or idx == len(pending):
            _write_csv(detailed_path, DETAILED_FIELDS, detailed_rows)
            logger.info("Transcribed %d/%d pending clips (latest=%s lang=%s status=%s)", idx, len(pending), row["segment_id"], lang_label, review_status)

    _write_csv(detailed_path, DETAILED_FIELDS, detailed_rows)
    counts = export_metadata_and_review_queue(detailed_rows, metadata_path, review_path)
    return counts


def export_metadata_and_review_queue(
    detailed_rows: List[Dict[str, str]],
    metadata_path: Path,
    review_path: Path,
) -> Dict[str, int]:
    """Write approved transcripts to metadata.csv and sort uncertain clips into review queue."""
    approved = [r for r in detailed_rows if r.get("review_status") == "approved"]
    needs_review = sorted(
        [r for r in detailed_rows if r.get("review_status") == "needs_review"],
        key=lambda r: float(r.get("review_priority") or 0.0),
    )
    rejected = [r for r in detailed_rows if r.get("review_status") == "rejected"]

    metadata_rows = [{k: r[k] for k in METADATA_FIELDS} for r in approved]
    _write_csv(metadata_path, METADATA_FIELDS, metadata_rows)
    _write_csv(review_path, DETAILED_FIELDS, needs_review)

    logger.info(
        "Transcript export: approved=%d -> %s | needs_review=%d -> %s | rejected=%d",
        len(approved),
        metadata_path,
        len(needs_review),
        review_path,
        len(rejected),
    )
    return {"approved": len(approved), "needs_review": len(needs_review), "rejected": len(rejected)}


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    """Atomically persist CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe accepted speech clips and build metadata.csv.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    transcribe_accepted_segments(cfg, max_segments=args.max_segments, resume=not args.no_resume)


if __name__ == "__main__":
    main()
