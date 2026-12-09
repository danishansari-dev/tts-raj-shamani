"""Phase 5 pretrained baseline benchmark across VoxCPM2 and IndicF5 on fixed prompts."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch

from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)


def _find_clean_anchor_clip(processed_dir: Path) -> Path:
    """Select a clean 6-12s Raj Shamani WAV clip as voice-cloning reference."""
    candidates = sorted(processed_dir.rglob("*.wav"))
    for p in candidates:
        info = sf.info(str(p))
        if 6.0 <= info.duration <= 12.0:
            return p
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No processed reference WAVs found in {processed_dir}")


def benchmark_voxcpm2_baseline(
    prompts: List[Dict[str, Any]],
    ref_wav: Path,
    ref_text: str,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Run zero-shot voice cloning with pretrained openbmb/VoxCPM2 across all test scenarios."""
    from voxcpm import VoxCPM

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t_load0 = time.perf_counter()
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    load_sec = round(time.perf_counter() - t_load0, 2)
    sr = int(getattr(model.tts_model, "sample_rate", 48000))
    logger.info("Loaded openbmb/VoxCPM2 in %.2fs (sr=%d)", load_sec, sr)

    records: List[Dict[str, Any]] = []
    for item in prompts:
        pid = item["id"]
        text = item["text"].strip()
        out_wav = out_dir / f"{pid}.wav"
        t0 = time.perf_counter()
        if ref_text:
            wav = model.generate(
                text=text,
                prompt_wav_path=str(ref_wav),
                prompt_text=ref_text,
                reference_wav_path=str(ref_wav),
                cfg_value=2.0,
                inference_timesteps=10,
                seed=42,
                retry_badcase=True,
            )
        else:
            wav = model.generate(
                text=text,
                reference_wav_path=str(ref_wav),
                cfg_value=2.0,
                inference_timesteps=10,
                seed=42,
                retry_badcase=True,
            )
        gen_time = round(time.perf_counter() - t0, 3)
        arr = np.asarray(wav, dtype=np.float32)
        sf.write(str(out_wav), arr, sr, subtype="PCM_16")
        dur_sec = round(len(arr) / float(sr), 3)
        records.append(
            {
                "experiment": "voxcpm2_pretrained_baseline",
                "prompt_id": pid,
                "category": item["category"],
                "language": item["language"],
                "audio_file": str(out_wav),
                "reference_text": text,
                "duration_sec": dur_sec,
                "generation_time_sec": gen_time,
                "rtf": round(gen_time / max(dur_sec, 1e-4), 4),
                "sample_rate": sr,
                "model_load_sec": load_sec,
            }
        )
        logger.info("VoxCPM2 baseline %s (%s): dur=%.2fs gen=%.2fs rtf=%.3f", pid, item["language"], dur_sec, gen_time, records[-1]["rtf"])

    if torch.cuda.is_available():
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        logger.info("VoxCPM2 peak CUDA VRAM: %.2f GB", peak_gb)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pretrained VoxCPM2 on fixed evaluation prompts.")
    parser.add_argument("--prompts", default="configs/eval_prompts.yaml")
    parser.add_argument("--ref-wav", default=None)
    parser.add_argument("--ref-text", default="")
    parser.add_argument("--out-dir", default="outputs/baseline_voxcpm2")
    parser.add_argument("--out-manifest", default="experiments/baseline_manifest.csv")
    args = parser.parse_args()

    setup_project_env()
    prompts = load_yaml(args.prompts)["prompts"]
    ref_wav = resolve_path(args.ref_wav) if args.ref_wav else _find_clean_anchor_clip(resolve_path("dataset/processed"))
    records = benchmark_voxcpm2_baseline(prompts, ref_wav, args.ref_text, resolve_path(args.out_dir))

    manifest_path = resolve_path(args.out_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    logger.info("Saved baseline benchmark manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
