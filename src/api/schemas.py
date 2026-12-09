"""Pydantic request and response schemas for the Raj Shamani TTS FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class SynthesizeRequest(BaseModel):
    """Request payload for single or long-form script synthesis."""

    text: str = Field(..., min_length=1, max_length=25000, description="English, Hindi, or Hinglish script.")
    language: Literal["English", "Hindi", "Hinglish"] = Field(default="Hinglish")
    speed: float = Field(default=1.0, ge=0.75, le=1.35)
    sample_rate: Literal[24000, 44100, 48000] = Field(default=48000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class BatchScriptItem(BaseModel):
    """Single script entry inside a batch synthesis request."""

    title: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=25000)
    language: Literal["English", "Hindi", "Hinglish"] = Field(default="Hinglish")
    speed: float = Field(default=1.0, ge=0.75, le=1.35)
    sample_rate: Literal[24000, 44100, 48000] = Field(default=48000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class BatchSynthesizeRequest(BaseModel):
    """Request payload for batch YouTube narration generation."""

    items: List[BatchScriptItem] = Field(..., min_length=1, max_length=20)


class RegenerateParagraphRequest(BaseModel):
    """Request payload to re-synthesize one paragraph inside a completed job."""

    paragraph_idx: int = Field(..., ge=0)
    text: Optional[str] = Field(default=None, max_length=8000)
    seed: int = Field(default=99, ge=0, le=2_147_483_647)


class JobStatusResponse(BaseModel):
    """Status and artifact metadata for an asynchronous synthesis job."""

    job_id: str
    title: str = "Untitled Script"
    status: Literal["queued", "running", "completed", "failed"]
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    message: str = ""
    language: str = "Hinglish"
    speed: float = 1.0
    sample_rate: int = 48000
    created_at: str
    total_duration_sec: Optional[float] = None
    generation_time_sec: Optional[float] = None
    paragraphs: List[str] = Field(default_factory=list)
    outputs: Dict[str, str] = Field(default_factory=dict)
    error: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)
