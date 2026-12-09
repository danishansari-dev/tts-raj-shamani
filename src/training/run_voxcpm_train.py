"""Reproducible VoxCPM2 LoRA and full fine-tuning launcher with VRAM guardrails and logging."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)


def set_reproducible_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inspect_gpu_profile() -> Dict[str, Any]:
    """Capture GPU device name, VRAM capacity, and CUDA version."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "cuda_version": torch.version.cuda,
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def prepare_runtime_config(
    base_cfg: Dict[str, Any],
    out_yaml: Path,
    gpu_profile: Dict[str, Any],
    voxcpm_repo_dir: Path,
) -> Path:
    """Resolve paths and apply VRAM-safe batch/token limits for the detected GPU."""
    cfg = dict(base_cfg)
    # Enforce VoxCPM2 AudioVAE encoder rate invariant.
    if int(cfg.get("sample_rate", 16000)) != 16000:
        raise ValueError("VoxCPM2 requires sample_rate: 16000 (AudioVAE encoder rate).")

    cfg["train_manifest"] = str(resolve_path(cfg["train_manifest"]))
    if cfg.get("val_manifest"):
        val_p = resolve_path(cfg["val_manifest"])
        cfg["val_manifest"] = str(val_p) if val_p.exists() else ""
    cfg["save_path"] = str(resolve_path(cfg["save_path"]))
    cfg["tensorboard"] = str(resolve_path(cfg["tensorboard"]))

    vram_gb = float(gpu_profile.get("vram_gb", 0.0))
    if 0 < vram_gb < 18.0:
        # 16 GB T4 profile: tighten tokens & worker counts to fit 15 GB VRAM and 12.7 GB Colab RAM.
        cfg["batch_size"] = 1
        cfg["grad_accum_steps"] = max(int(cfg.get("grad_accum_steps", 16)), 16)
        cfg["max_batch_tokens"] = min(int(cfg.get("max_batch_tokens", 4096)), 1024)
        cfg["num_workers"] = 0
        cfg["preprocessing_num_workers"] = 1
        logger.warning(
            "Detected %.2f GB VRAM (<18 GB); clamping batch_size=1, max_batch_tokens=%d",
            vram_gb,
            cfg["max_batch_tokens"],
        )

    # Remove wrapper-only keys not recognized by OpenBMB argbind train().
    for extra_key in ("seed", "ref_audio_mix_ratio"):
        cfg.pop(extra_key, None)

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def launch_training(
    config_path: str | Path,
    voxcpm_repo_dir: str | Path,
    experiment_name: str = "voxcpm2_raj_lora",
) -> Dict[str, Any]:
    """Run OpenBMB's train_voxcpm_finetune.py with seed control and experiment logging."""
    setup_project_env()
    base_cfg = load_yaml(config_path)
    seed = int(base_cfg.get("seed", 42))
    set_reproducible_seed(seed)

    gpu_info = inspect_gpu_profile()
    if not gpu_info["cuda_available"]:
        raise RuntimeError("CUDA GPU is required for VoxCPM2 fine-tuning; none detected locally.")

    repo_dir = Path(voxcpm_repo_dir)
    train_script = repo_dir / "scripts" / "train_voxcpm_finetune.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Expected OpenBMB training script at {train_script}")

    exp_dir = resolve_path(f"experiments/{experiment_name}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    runtime_yaml = prepare_runtime_config(
        base_cfg,
        out_yaml=exp_dir / "resolved_training_config.yaml",
        gpu_profile=gpu_info,
        voxcpm_repo_dir=repo_dir,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = str(seed)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(train_script), "--config_path", str(runtime_yaml.resolve())],
        env=env,
        cwd=str(repo_dir),
    )
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "experiment": experiment_name,
        "return_code": proc.returncode,
        "elapsed_sec": elapsed,
        "gpu": gpu_info,
        "config_file": str(runtime_yaml),
        "save_path": str(resolve_path(base_cfg["save_path"])),
    }
    (exp_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"VoxCPM2 training exited with code {proc.returncode}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch reproducible VoxCPM2 fine-tuning.")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--voxcpm-repo", required=True, help="Path to cloned OpenBMB/VoxCPM repository")
    parser.add_argument("--experiment-name", default="voxcpm2_raj_lora")
    args = parser.parse_args()

    launch_training(args.config, args.voxcpm_repo, experiment_name=args.experiment_name)


if __name__ == "__main__":
    main()
