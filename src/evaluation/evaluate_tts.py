"""Objective TTS evaluation suite: ASR WER/CER, ECAPA speaker similarity, RTF, SNR, and prosody."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import soundfile as sf
import soxr
from faster_whisper import WhisperModel
from jiwer import cer, wer

from src.audio_processing.quality_filter import assess_segment_quality
from src.diarization.speaker_diarizer import TargetSpeakerVerifier
from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)


def normalize_eval_text(text: str) -> str:
    """Lowercase and strip punctuation while preserving Devanagari and Latin words."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def estimate_prosody_metrics(audio: np.ndarray, sr: int) -> Dict[str, float]:
    """Estimate pitch contour dispersion and speech-to-pause cadence."""
    if sr != 16000:
        audio_16k = soxr.resample(audio.astype(np.float32), sr, 16000)
    else:
        audio_16k = audio.astype(np.float32)

    f0 = librosa.yin(audio_16k, fmin=65.0, fmax=350.0, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=audio_16k, frame_length=1024, hop_length=256)[0]
    voiced = f0[(rms > np.percentile(rms, 30)) & (f0 > 70.0) & (f0 < 330.0)]
    active_ratio = float(np.mean(rms > (0.15 * float(np.max(rms) + 1e-6))))

    return {
        "pitch_mean_hz": round(float(np.mean(voiced)), 2) if len(voiced) else 0.0,
        "pitch_std_hz": round(float(np.std(voiced)), 2) if len(voiced) else 0.0,
        "voiced_ratio": round(active_ratio, 3),
    }


def compute_heldout_centroid(test_csv: Path, verifier: TargetSpeakerVerifier, max_clips: int = 12) -> np.ndarray:
    """Build speaker reference centroid strictly from held-out test split recordings."""
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    clips: List[np.ndarray] = []
    for row in rows[:max_clips]:
        wav_path = resolve_path(row["audio_file"])
        if not wav_path.exists():
            continue
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000)
        clips.append(audio)
    if not clips:
        raise RuntimeError(f"No held-out audio files found via {test_csv}")
    return verifier.build_centroid_from_clips(clips)


def evaluate_generated_manifest(
    eval_manifest_csv: Path,
    heldout_test_csv: Path,
    out_json: Path,
    out_csv: Path,
    whisper_model_size: str = "large-v3",
) -> Dict[str, Any]:
    """Evaluate generated TTS samples in `eval_manifest_csv` using objective metrics."""
    setup_project_env()
    verifier = TargetSpeakerVerifier()
    heldout_centroid = compute_heldout_centroid(heldout_test_csv, verifier)

    whisper_cache = resolve_path(".cache/whisper")
    whisper_cache.mkdir(parents=True, exist_ok=True)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    asr = WhisperModel(whisper_model_size, device=device, compute_type=compute_type, download_root=str(whisper_cache))

    with eval_manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle))

    results: List[Dict[str, Any]] = []
    for item in entries:
        wav_path = resolve_path(item["audio_file"])
        ref_text = item["reference_text"]
        gen_time = float(item.get("generation_time_sec") or 0.0)

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        dur_sec = len(audio) / float(sr)
        rtf = round(gen_time / max(dur_sec, 1e-4), 4) if gen_time > 0 else 0.0

        audio_16k = soxr.resample(audio, sr, 16000) if sr != 16000 else audio
        emb = verifier.embed_16k(audio_16k)
        spk_sim = round(float(np.dot(emb, heldout_centroid)), 4)

        qa = assess_segment_quality(audio, sr, min_duration_sec=0.5, max_duration_sec=600.0, min_snr_db=0.0, max_music_ratio=1.0)
        prosody = estimate_prosody_metrics(audio, sr)

        segs, info = asr.transcribe(
            audio_16k,
            language=None,
            beam_size=2,
            temperature=[0.0, 0.2],
            condition_on_previous_text=False,
        )
        hyp_text = " ".join(s.text.strip() for s in segs).strip()

        norm_ref = normalize_eval_text(ref_text)
        norm_hyp = normalize_eval_text(hyp_text)
        sample_wer = round(float(wer(norm_ref, norm_hyp)), 4) if norm_ref else 0.0
        sample_cer = round(float(cer(norm_ref, norm_hyp)), 4) if norm_ref else 0.0

        results.append(
            {
                "experiment": item.get("experiment", "unknown"),
                "prompt_id": item["prompt_id"],
                "category": item.get("category", ""),
                "language": item.get("language", ""),
                "duration_sec": round(dur_sec, 2),
                "generation_time_sec": round(gen_time, 2),
                "rtf": rtf,
                "wer": sample_wer,
                "cer": sample_cer,
                "speaker_similarity": spk_sim,
                "snr_db": qa.metrics.get("snr_db", 0.0),
                "clip_ratio": qa.metrics.get("clip_ratio", 0.0),
                "pitch_mean_hz": prosody["pitch_mean_hz"],
                "pitch_std_hz": prosody["pitch_std_hz"],
                "voiced_ratio": prosody["voiced_ratio"],
                "asr_detected_lang": info.language,
                "asr_transcript": hyp_text,
                "reference_text": ref_text,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if results:
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    # Aggregate by experiment and language
    by_exp: Dict[str, Any] = {}
    for exp_name in sorted({r["experiment"] for r in results}):
        sub = [r for r in results if r["experiment"] == exp_name]
        by_exp[exp_name] = {
            "count": len(sub),
            "mean_wer": round(sum(r["wer"] for r in sub) / len(sub), 4),
            "mean_cer": round(sum(r["cer"] for r in sub) / len(sub), 4),
            "mean_speaker_similarity": round(sum(r["speaker_similarity"] for r in sub) / len(sub), 4),
            "mean_rtf": round(sum(r["rtf"] for r in sub) / len(sub), 4),
            "mean_snr_db": round(sum(r["snr_db"] for r in sub) / len(sub), 2),
        }

    out_json.write_text(json.dumps({"summary": by_exp, "samples": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Evaluation report written to %s -> %s", out_json, by_exp)
    return by_exp


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthesized TTS samples objectively.")
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--heldout-csv", default="dataset/splits/test.csv")
    parser.add_argument("--out-json", default="experiments/eval_metrics.json")
    parser.add_argument("--out-csv", default="experiments/eval_metrics.csv")
    parser.add_argument("--whisper-model", default="large-v3")
    args = parser.parse_args()

    evaluate_generated_manifest(
        eval_manifest_csv=resolve_path(args.eval_manifest),
        heldout_test_csv=resolve_path(args.heldout_csv),
        out_json=resolve_path(args.out_json),
        out_csv=resolve_path(args.out_csv),
        whisper_model_size=args.whisper_model,
    )


if __name__ == "__main__":
    main()
