# System Architecture

## 1. End-to-End Pipeline Overview

The system separates **compute-intensive ML training/evaluation** (executed on Google Colab GPUs) from **lightweight local orchestration, audio post-processing, and web serving**:

```text
Authorized Sources (RSS / YouTube)
  └─> [P2] Data Collection & Audio Extraction (48 kHz mono WAV)
        └─> [P3] Silero VAD + PyAnnote Diarization + ECAPA-TDNN Speaker Verification
              └─> [P4] faster-whisper large-v3 Transcription + Quality Gates + Zero-Leakage Splits
                    └─> [P5–P6] Google Colab T4: VoxCPM2 Baseline & LoRA Fine-Tuning (MyDrive/Raj_Shamani_TTS/)
                          └─> [P9] FastAPI Backend + LongFormSynthesizer + React/Vite Studio UI
```

---

## 2. Core Components

### 2.1 Inference Engine (`src/inference/tts_engine.py`)
`VoxCPMInferenceEngine` supports two execution modes configured via `configs/inference_config.yaml` and environment variables:
1. **Local GPU Mode:** Loads `openbmb/VoxCPM2` plus an optional LoRA checkpoint (`checkpoints/voxcpm2_raj_shamani_lora`) when `voxcpm` and a compatible GPU runtime are available.
2. **Remote Worker Mode (`TTS_REMOTE_WORKER_URL`):** Forwards synthesis requests to a remote Colab/Cloud GPU worker endpoint, allowing the local workstation or Docker container to serve the full Studio UI without local GPU VRAM constraints.

### 2.2 Long-Form Script Synthesizer (`src/inference/longform_synthesizer.py`)
`LongFormSynthesizer` prepares YouTube scripts for natural conversational pacing:
- Splits input scripts into paragraph blocks and sentence-bounded chunks (`max_chars_per_chunk`).
- Synthesizes each chunk independently and stitches waveforms with configurable crossfade and inter-sentence / inter-paragraph pause durations.
- Applies target LUFS loudness normalization (`-16.0 LUFS`) and peak limiting (`-1.0 dBFS`).
- Exports **48 kHz WAV** and **192 kbps MP3** via `ffmpeg`, plus per-paragraph audio caches enabling targeted paragraph regeneration (`POST /jobs/{job_id}/regenerate-paragraph`) without re-synthesizing the entire script.

### 2.3 FastAPI & React Studio (`src/api/`, `frontend/`)
- **REST Endpoints:** `/health`, `/experiments/summary`, `/synthesize`, `/synthesize/batch`, `/jobs/{job_id}`, `/jobs/{job_id}/regenerate-paragraph`, `/jobs/{job_id}/download/{fmt}`, and `/history`.
- **Frontend:** React 18 + TypeScript + Vite + Tailwind CSS Studio supporting single-script and batch narration, English/Hindi/Hinglish presets, speed/sample-rate/seed controls, audio playback, WAV/MP3 export, and paragraph-level re-synthesis.
