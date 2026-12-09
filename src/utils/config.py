"""Shared configuration and path utilities for the Raj Shamani TTS pipeline."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml

# Resolve repository root relative to this module so scripts work regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def setup_project_env() -> None:
    """Pin ML caches inside the project workspace on D: to protect low-space C: drive."""
    cache_root = PROJECT_ROOT / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("UV_CACHE_DIR", str(cache_root / "uv"))


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a consistent console logger for pipeline scripts."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file relative to project root if not absolute."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return data


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT when given as a relative path."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
