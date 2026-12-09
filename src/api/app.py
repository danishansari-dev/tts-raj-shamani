"""FastAPI application for Raj Shamani Neural TTS synthesis, job management, and exports."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    BatchSynthesizeRequest,
    JobStatusResponse,
    RegenerateParagraphRequest,
    SynthesizeRequest,
)
from src.inference.longform_synthesizer import LongFormSynthesizer
from src.inference.tts_engine import VoxCPMInferenceEngine
from src.utils.config import get_logger, load_yaml, resolve_path

logger = get_logger(__name__)


class TTSJobManager:
    """Coordinates async TTS synthesis jobs, paragraph regeneration, and disk-backed history."""

    def __init__(self, synthesizer: Optional[LongFormSynthesizer] = None, config_path: str = "configs/inference_config.yaml") -> None:
        self.config_path = config_path
        self._synthesizer = synthesizer
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        # Single GPU/worker executor prevents concurrent VRAM contention on 2B VoxCPM2.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-worker")
        self._load_existing_jobs()

    def get_synthesizer(self) -> LongFormSynthesizer:
        """Lazily initialize the VoxCPM2 + LongFormSynthesizer stack on first synthesis request."""
        if self._synthesizer is None:
            engine = VoxCPMInferenceEngine(self.config_path)
            self._synthesizer = LongFormSynthesizer(engine=engine, config_path=self.config_path)
        return self._synthesizer

    def _jobs_root(self) -> Path:
        cfg = load_yaml(self.config_path)
        return resolve_path(cfg.get("export", {}).get("output_dir", "outputs")) / "jobs"

    def _load_existing_jobs(self) -> None:
        """Restore completed job metadata from disk so history persists across restarts."""
        root = self._jobs_root()
        if not root.exists():
            return
        for meta_file in sorted(root.glob("*/metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                jid = data.get("job_id") or meta_file.parent.name
                outputs = {}
                if data.get("wav_path"):
                    outputs["wav"] = data["wav_path"]
                if data.get("mp3_path"):
                    outputs["mp3"] = data["mp3_path"]
                self._jobs[jid] = {
                    "job_id": jid,
                    "title": data.get("title", f"Narration {jid[:6]}"),
                    "status": "completed",
                    "progress": 100.0,
                    "message": "Completed",
                    "language": data.get("language", "Hinglish"),
                    "speed": float(data.get("speed", 1.0)),
                    "sample_rate": int(data.get("sample_rate", 48000)),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(meta_file.stat().st_mtime)),
                    "total_duration_sec": data.get("duration_sec"),
                    "generation_time_sec": data.get("generation_time_sec"),
                    "paragraphs": data.get("paragraphs", []),
                    "outputs": outputs,
                    "error": None,
                }
            except Exception as exc:
                logger.warning("Skipping unreadable job metadata %s: %s", meta_file, exc)

    def submit_job(
        self,
        text: str,
        language: str = "Hinglish",
        speed: float = 1.0,
        sample_rate: int = 48000,
        seed: int = 42,
        title: str = "YouTube Narration",
    ) -> Dict[str, Any]:
        """Enqueue a synthesis request and return initial job metadata immediately."""
        jid = uuid.uuid4().hex[:12]
        record: Dict[str, Any] = {
            "job_id": jid,
            "title": title,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for synthesis",
            "language": language,
            "speed": speed,
            "sample_rate": sample_rate,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_duration_sec": None,
            "generation_time_sec": None,
            "paragraphs": [],
            "outputs": {},
            "error": None,
        }
        with self._lock:
            self._jobs[jid] = record

        def _run() -> None:
            with self._lock:
                self._jobs[jid]["status"] = "running"
                self._jobs[jid]["message"] = "Preparing synthesis..."

            def _progress(idx: int, total: int, msg: str) -> None:
                pct = round(100.0 * idx / max(total, 1), 1)
                with self._lock:
                    self._jobs[jid]["progress"] = pct
                    self._jobs[jid]["message"] = msg

            try:
                synth = self.get_synthesizer()
                res = synth.generate_script(
                    script=text,
                    language=language,
                    speed=speed,
                    sample_rate=sample_rate,
                    seed=seed,
                    job_id=jid,
                    progress_cb=_progress,
                )
                # Persist title into metadata.json so restarts preserve batch/script names.
                job_meta = self._jobs_root() / jid / "metadata.json"
                if job_meta.exists():
                    payload = json.loads(job_meta.read_text(encoding="utf-8"))
                    payload["title"] = title
                    job_meta.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

                outputs = {}
                if res.get("wav_path"):
                    outputs["wav"] = res["wav_path"]
                if res.get("mp3_path"):
                    outputs["mp3"] = res["mp3_path"]

                with self._lock:
                    self._jobs[jid].update(
                        {
                            "status": "completed",
                            "progress": 100.0,
                            "message": "Synthesis completed",
                            "total_duration_sec": res.get("duration_sec"),
                            "generation_time_sec": res.get("generation_time_sec"),
                            "paragraphs": res.get("paragraphs", []),
                            "outputs": outputs,
                        }
                    )
            except Exception as exc:
                logger.exception("Synthesis job %s failed", jid)
                with self._lock:
                    self._jobs[jid].update(
                        {
                            "status": "failed",
                            "message": "Synthesis failed",
                            "error": str(exc),
                        }
                    )

        self._executor.submit(_run)
        return dict(record)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a snapshot of one job by ID."""
        with self._lock:
            item = self._jobs.get(job_id)
            return dict(item) if item else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        """Return all known synthesis jobs ordered newest first."""
        with self._lock:
            items = [dict(v) for v in self._jobs.values()]
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    def regenerate_paragraph(self, job_id: str, paragraph_idx: int, new_text: Optional[str], seed: int) -> Dict[str, Any]:
        """Re-render a single paragraph synchronously and update job metadata."""
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"Unknown job_id: {job_id}")
        synth = self.get_synthesizer()
        res = synth.regenerate_paragraph(job_id=job_id, paragraph_idx=paragraph_idx, new_text=new_text, seed=seed)
        outputs = {}
        if res.get("wav_path"):
            outputs["wav"] = res["wav_path"]
        if res.get("mp3_path"):
            outputs["mp3"] = res["mp3_path"]
        with self._lock:
            self._jobs[job_id].update(
                {
                    "status": "completed",
                    "progress": 100.0,
                    "message": f"Regenerated paragraph {paragraph_idx + 1}",
                    "total_duration_sec": res.get("duration_sec"),
                    "paragraphs": res.get("paragraphs", []),
                    "outputs": outputs,
                }
            )
            return dict(self._jobs[job_id])


def create_app(synthesizer: Optional[LongFormSynthesizer] = None, config_path: str = "configs/inference_config.yaml") -> FastAPI:
    """Create configured FastAPI app; accepts optional injected synthesizer for unit tests."""
    app = FastAPI(
        title="Raj Shamani Neural TTS API",
        version="1.0.0",
        description="Single-speaker English, Hindi, and Hinglish narration service powered by VoxCPM2.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("TTS_CORS_ORIGINS", "*").split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.job_manager = TTSJobManager(synthesizer=synthesizer, config_path=config_path)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        cfg = load_yaml(config_path)
        m_cfg = cfg.get("model", {})
        lora_rel = str(m_cfg.get("lora_checkpoint_path", "")).strip()
        lora_exists = bool(lora_rel and resolve_path(lora_rel).exists())
        return {
            "status": "ok",
            "model_id": m_cfg.get("base_model_id", "openbmb/VoxCPM2"),
            "lora_checkpoint_path": lora_rel,
            "lora_loaded": lora_exists,
            "remote_worker_url": os.getenv("TTS_REMOTE_WORKER_URL", "").strip() or None,
            "sample_rate": int(m_cfg.get("sample_rate", 48000)),
        }

    @app.get("/experiments/summary")
    def experiments_summary() -> Dict[str, Any]:
        stats_p = resolve_path("experiments/dataset_stats.json")
        base_p = resolve_path("experiments/baseline/baseline_eval_metrics.json")
        eval_p = resolve_path("experiments/lora/lora_eval_metrics.json")
        if not eval_p.exists():
            eval_p = resolve_path("experiments/eval/eval_metrics.json")
        return {
            "dataset": json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else None,
            "baseline_eval": json.loads(base_p.read_text(encoding="utf-8")) if base_p.exists() else None,
            "lora_eval": json.loads(eval_p.read_text(encoding="utf-8")) if eval_p.exists() else None,
        }

    @app.post("/synthesize", response_model=JobStatusResponse)
    def synthesize(req: SynthesizeRequest) -> JobStatusResponse:
        title = req.text.strip().splitlines()[0][:64] or "YouTube Narration"
        rec = app.state.job_manager.submit_job(
            text=req.text,
            language=req.language,
            speed=req.speed,
            sample_rate=req.sample_rate,
            seed=req.seed,
            title=title,
        )
        return JobStatusResponse(**rec)

    @app.post("/synthesize/batch")
    def synthesize_batch(req: BatchSynthesizeRequest) -> Dict[str, Any]:
        jobs = []
        for item in req.items:
            rec = app.state.job_manager.submit_job(
                text=item.text,
                language=item.language,
                speed=item.speed,
                sample_rate=item.sample_rate,
                seed=item.seed,
                title=item.title,
            )
            jobs.append(JobStatusResponse(**rec))
        return {"count": len(jobs), "jobs": jobs}

    @app.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        rec = app.state.job_manager.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return JobStatusResponse(**rec)

    @app.post("/jobs/{job_id}/regenerate-paragraph", response_model=JobStatusResponse)
    def regenerate_paragraph(job_id: str, req: RegenerateParagraphRequest) -> JobStatusResponse:
        try:
            rec = app.state.job_manager.regenerate_paragraph(
                job_id=job_id,
                paragraph_idx=req.paragraph_idx,
                new_text=req.text,
                seed=req.seed,
            )
            return JobStatusResponse(**rec)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}/download/{fmt}")
    def download_audio(job_id: str, fmt: str):
        fmt_clean = fmt.lower().strip()
        if fmt_clean not in ("wav", "mp3"):
            raise HTTPException(status_code=400, detail="Supported formats: wav, mp3")
        rec = app.state.job_manager.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        out_path_str = rec.get("outputs", {}).get(fmt_clean)
        if not out_path_str:
            raise HTTPException(status_code=404, detail=f"Format '{fmt_clean}' not available for job '{job_id}'")
        out_path = resolve_path(out_path_str)
        if not out_path.exists():
            raise HTTPException(status_code=404, detail="Audio file missing on disk")
        media = "audio/wav" if fmt_clean == "wav" else "audio/mpeg"
        return FileResponse(path=str(out_path), media_type=media, filename=f"raj_shamani_{job_id}.{fmt_clean}")

    @app.get("/history")
    def history() -> Dict[str, Any]:
        return {"jobs": app.state.job_manager.list_jobs()}

    # Serve production frontend bundle when built in frontend/dist (single-container Docker mode).
    dist_dir = resolve_path("frontend/dist")
    if dist_dir.exists() and dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
