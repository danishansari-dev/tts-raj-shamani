"""Unified inference wrapper supporting VoxCPM2 base, LoRA checkpoints, and remote workers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import requests
import soundfile as sf

from src.utils.config import get_logger, load_yaml, resolve_path, setup_project_env

logger = get_logger(__name__)


class VoxCPMInferenceEngine:
    """Loads VoxCPM2 (base or LoRA-adapted) locally or proxies to a remote GPU worker."""

    def __init__(self, config_path: str | Path = "configs/inference_config.yaml") -> None:
        setup_project_env()
        self.cfg: Dict[str, Any] = load_yaml(config_path)
        self.model_cfg = self.cfg["model"]
        self.ref_cfg = self.cfg.get("reference", {})
        self.remote_url = os.getenv("TTS_REMOTE_WORKER_URL", "").strip()
        self._model = None
        self.sample_rate = int(self.model_cfg.get("sample_rate", 48000))

    def _ensure_local_model(self) -> None:
        """Lazily load VoxCPM2 + optional LoRA weights on GPU/MPS/CPU when invoked locally."""
        if self._model is not None:
            return
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "voxcpm package is not installed in this environment. "
                "Run inference inside the GPU environment (Colab/Docker/Cloud GPU) "
                "or set TTS_REMOTE_WORKER_URL to a running GPU inference server."
            ) from exc

        base_id = str(self.model_cfg.get("base_model_id", "openbmb/VoxCPM2"))
        lora_rel = str(self.model_cfg.get("lora_checkpoint_path", "")).strip()
        lora_path = resolve_path(lora_rel) if lora_rel else None
        use_lora = lora_path is not None and lora_path.exists()

        device = str(self.model_cfg.get("device", "auto"))
        optimize = bool(self.model_cfg.get("optimize", True))
        load_denoiser = bool(self.model_cfg.get("load_denoiser", False))

        logger.info("Loading VoxCPM2 base=%s lora=%s device=%s", base_id, lora_path if use_lora else None, device)
        kwargs: Dict[str, Any] = {"load_denoiser": load_denoiser, "optimize": optimize}
        if device != "auto":
            kwargs["device"] = device
        if use_lora:
            kwargs["lora_weights_path"] = str(lora_path)

        self._model = VoxCPM.from_pretrained(base_id, **kwargs)
        self.sample_rate = int(getattr(self._model.tts_model, "sample_rate", 48000))

    def synthesize_chunk(
        self,
        text: str,
        seed: Optional[int] = None,
        cfg_value: Optional[float] = None,
        inference_timesteps: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """Generate a single speech waveform for `text` using Raj Shamani's voice identity."""
        seed_val = int(seed if seed is not None else self.model_cfg.get("default_seed", 42))
        cfg_val = float(cfg_value if cfg_value is not None else self.model_cfg.get("cfg_value", 2.0))
        steps_val = int(inference_timesteps if inference_timesteps is not None else self.model_cfg.get("inference_timesteps", 10))

        if self.remote_url:
            resp = requests.post(
                f"{self.remote_url.rstrip('/')}/synthesize_chunk",
                json={"text": text, "seed": seed_val, "cfg_value": cfg_val, "inference_timesteps": steps_val},
                timeout=180,
            )
            resp.raise_for_status()
            import io

            wav, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
            return wav.astype(np.float32), int(sr)

        self._ensure_local_model()
        prompt_wav = self.ref_cfg.get("prompt_wav_path", "")
        prompt_text = self.ref_cfg.get("prompt_text", "")
        ref_wav = self.ref_cfg.get("reference_wav_path", "")

        gen_kwargs: Dict[str, Any] = {
            "text": text,
            "cfg_value": cfg_val,
            "inference_timesteps": steps_val,
            "seed": seed_val,
            "retry_badcase": bool(self.model_cfg.get("retry_badcase", True)),
        }
        if prompt_wav and resolve_path(prompt_wav).exists() and prompt_text:
            gen_kwargs["prompt_wav_path"] = str(resolve_path(prompt_wav))
            gen_kwargs["prompt_text"] = prompt_text
        if ref_wav and resolve_path(ref_wav).exists():
            gen_kwargs["reference_wav_path"] = str(resolve_path(ref_wav))

        wav = self._model.generate(**gen_kwargs)
        return np.asarray(wav, dtype=np.float32), self.sample_rate
