# Raj Shamani Neural Text-to-Speech (TTS) Studio

An end-to-end, single-speaker neural Text-to-Speech (TTS) system fine-tuned on authorized voice recordings of **Raj Shamani** for long-form YouTube narration across **English**, **Hindi**, and **Hinglish**, powered by **`openbmb/VoxCPM2`** (Apache-2.0), a **FastAPI** orchestration backend, and a **React + TypeScript + Vite + Tailwind CSS** Studio web application.

---

## Highlights & Verified Results

- **+20.4% Speaker Similarity Gain:** 150 steps of LoRA adaptation (`r=32`, `alpha=32`, `bf16`) improved mean **ECAPA-TDNN** cosine speaker similarity from **`0.5874`** (zero-shot baseline) to **`0.7070`** across 14 fixed evaluation prompts—exceeding Raj Shamani's natural dataset self-similarity (`0.6869`).
- **Curated Single-Speaker Corpus:** Automated pipeline isolated **`884` verified clips (`3.847 hours` / `230.83 min`, 48 kHz mono, `35.48 dB` mean SNR)** across English (`707`), Hinglish (`143`), Hindi (`32`), and Urdu-script (`2`) with zero-leakage session splits (`671 train / 118 val / 95 test`).
- **Long-Form YouTube Studio:** Paragraph/sentence-bounded chunking, crossfaded pause control, `-16.0 LUFS` loudness mastering, WAV/MP3 exports, batch script queuing, and per-paragraph regeneration.
- **15 GB T4 Memory Engineering:** Resolved CPU RAM `rc=-9` OOM and `MiniCPMModel.forward` CUDA OOM via `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `max_batch_tokens=1024`, and `num_workers=0`.

---

## Head-to-Head Evaluation (14 Fixed Prompts)

Evaluated with `src/evaluation/evaluate_tts.py` (`faster-whisper large-v3` WER/CER + `speechbrain/spkrec-ecapa-voxceleb` cosine similarity + `librosa` SNR/F0) against held-out test recordings:

| Metric | Exp 1: `VoxCPM2` Zero-Shot Baseline | Exp 2/3: `VoxCPM2` LoRA (`step_0000150`) | Delta |
|---|---:|---:|---:|
| **Mean Speaker Similarity (`ECAPA-SIM`)** | `0.5874` | **`0.7070`** | **`+0.1196` (+20.4%)** |
| **Mean WER** | **`0.0778`** (7.78%) | `0.1115` (11.15%) | `+0.0337` |
| **Mean CER** | **`0.0547`** (5.47%) | `0.0869` (8.69%) | `+0.0322` |
| **Mean Real-Time Factor (T4 GPU)** | **`2.0469x`** | `2.3614x` | `+0.3145x` |
| **Mean Signal-to-Noise Ratio** | **`32.44 dB`** | `26.84 dB` | `-5.60 dB` |
| **Peak Clipping Ratio** | `0.0000` | `0.0000` | `0.0000` |

> **Audio Samples:** Listen to all 14 synthesized LoRA WAV clips in [`experiments/lora/audio/`](experiments/lora/audio/) (e.g., [`youtube_longform_01.wav`](experiments/lora/audio/youtube_longform_01.wav), [`en_long_01.wav`](experiments/lora/audio/en_long_01.wav), [`story_01.wav`](experiments/lora/audio/story_01.wav), [`question_02.wav`](experiments/lora/audio/question_02.wav)) and compare against [`experiments/baseline/`](experiments/baseline/) using [`experiments/mos_listening_sheet.csv`](experiments/mos_listening_sheet.csv).

---

## System Architecture

```text
Authorized Sources (RSS / YouTube)
  └─> [P2] Data Collection & 48 kHz Extraction (src/data_collection/)
        └─> [P3] Silero VAD + Multi-Speaker Diarization + ECAPA Verification (src/diarization/)
              └─> [P4] faster-whisper large-v3 Transcription & Session Splits (src/transcription/, src/dataset_validation/)
                    └─> [P5–P7] Cloud GPU (Colab / Kaggle T4): VoxCPM2 Baseline, LoRA Training & Eval (src/training/, src/evaluation/)
                          └─> [P8–P9] LongFormSynthesizer + FastAPI Backend + React/Vite/Tailwind Studio (src/inference/, src/api/, frontend/)
```

---

## Project Milestone Tracker

| Phase | Milestone | Status | Key Artifact / Result |
|---|---|---|---|
| **P0–P1** | Model Selection & Compute Setup | Completed | Selected `openbmb/VoxCPM2` over CosyVoice, F5-TTS, Chatterbox, and OpenVoice ([`research/MODEL_SELECTION.md`](research/MODEL_SELECTION.md)). |
| **P2–P4** | Data Curation, Isolation & Splits | Completed | 32 authorized sources → `884` approved clips (`3.847 hrs`, `35.48 dB` SNR, `0.6869` ECAPA sim), zero-leakage splits ([`research/DATASET_REPORT.md`](research/DATASET_REPORT.md)). |
| **P5** | Pretrained Baseline (Exp 1) | Completed | 14-prompt zero-shot benchmark on Colab T4 (`0.0778` WER, `0.5874` ECAPA-SIM) ([`experiments/baseline/baseline_eval_metrics.json`](experiments/baseline/baseline_eval_metrics.json)). |
| **P6** | LoRA Fine-Tuning (Exp 2) | Completed | 150 steps (`4.18` epochs, `10,946.23s` / `3.04 hrs`) on Kaggle T4; best `val loss/total = 0.9419` at step 100 ([`research/TRAINING_REPORT.md`](research/TRAINING_REPORT.md)). |
| **P7** | Fine-Tuned Evaluation (Exp 3) | Completed | 14-prompt LoRA eval on Kaggle T4 (`0.7070` ECAPA-SIM, `+20.4%` vs baseline) ([`research/MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md)). |
| **P8** | Long-Form Speech Generation | Completed | Paragraph/sentence chunking, crossfade pauses, `-16 LUFS` mastering, WAV/MP3 export ([`src/inference/longform_synthesizer.py`](src/inference/longform_synthesizer.py)). |
| **P9** | Inference API & Web Studio | Completed | FastAPI server ([`src/api/app.py`](src/api/app.py)) + React/Vite/Tailwind UI ([`frontend/`](frontend/)). |
| **P10** | Packaging & Documentation | Completed | Multi-stage `Dockerfile`, `docker-compose.yml`, Colab notebook, and [`docs/`](docs/). |

---

## Dataset Analysis Plots

| Duration & Language Distribution | Segment Histogram & Source Breakdown |
|---|---|
| ![Audio Duration Distribution](research/figures/01_audio_duration_distribution.png) | ![Segment Duration Histogram](research/figures/03_segment_duration_histogram.png) |
| ![Language Distribution](research/figures/02_language_distribution.png) | ![Recording Source Distribution](research/figures/05_recording_source_distribution.png) |

---

## Repository Layout

```text
tts-raj-shamani/
├── configs/                  # Data, training, inference, and 14-prompt eval YAML configs
├── dataset/                  # Source manifests, review queues, and zero-leakage split CSV/JSONLs
├── docs/                     # Architecture, dataset pipeline, deployment, and licensing guides
├── experiments/              # Dataset stats, baseline & LoRA metrics, 14 LoRA WAVs, and MOS sheet
├── frontend/                 # React 18 + TypeScript + Vite + Tailwind CSS Studio UI
├── notebooks/                # Colab master training notebook + Kaggle GPU worker & batch notebooks
├── research/                 # Model selection, dataset, evaluation, and training reports + plots
├── scripts/                  # PowerShell automation (kaggle_runner.ps1 for worker/batch jobs)
├── src/
│   ├── api/                  # FastAPI endpoints (/health, /synthesize, /jobs, /worker/connect, /experiments/summary) + gpu_worker.py
│   ├── audio_processing/     # Loudness normalization, VAD segmentation, SNR/clipping filters
│   ├── data_collection/      # Authorized RSS/audio discovery, validation, and extraction
│   ├── dataset_validation/   # Session-isolated splits & EDA visualization scripts
│   ├── diarization/          # Multi-speaker isolation & ECAPA-TDNN speaker verification
│   ├── evaluation/           # Whisper large-v3 WER/CER, ECAPA-SIM, SNR, and prosody evaluation
│   ├── inference/            # VoxCPM2 local/remote engine & long-form paragraph stitcher
│   ├── training/             # Baseline benchmark & LoRA launcher with VRAM/worker guardrails
│   └── transcription/        # faster-whisper large-v3 transcription & confidence gating
├── tests/                    # Automated pytest suite (23 tests)
├── Dockerfile                # Multi-stage Node 22 + Python 3.11 FastAPI + ffmpeg image
└── docker-compose.yml        # Containerized Studio deployment configuration
```

---

## Quick Start

### 1. Local Setup (API + Studio UI)
```powershell
git clone https://github.com/danishansari-dev/tts-raj-shamani.git
cd tts-raj-shamani

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

> **Note on Inference Hardware:** Running local neural synthesis requires a CUDA GPU with `voxcpm` installed (`pip install voxcpm`). On CPU-only laptops, launch the remote GPU worker (`src/api/gpu_worker.py`) on Kaggle/Colab via [`notebooks/kaggle_worker/Kaggle_GPU_TTS_Worker.ipynb`](notebooks/kaggle_worker/Kaggle_GPU_TTS_Worker.ipynb) (or `.\scripts\kaggle_runner.ps1 -Action push-worker`) and connect it at runtime in the Studio UI or via `POST /worker/connect` / `TTS_REMOTE_WORKER_URL`.

### 2. Docker Compose
```powershell
docker compose up --build
```

---

## Automated Testing (`pytest`)

Run the full automated test suite from the repository root:

```powershell
python -m pytest tests -q
```

Verified result: **`23 passed`** across three core areas:

| Test Area | Test Modules | Verified Coverage |
|---|---|---|
| **Audio Curation & Dataset Pipeline** | [`test_data_collection.py`](tests/test_data_collection.py), [`test_audio_processing.py`](tests/test_audio_processing.py), [`test_transcription_and_splits.py`](tests/test_transcription_and_splits.py) | Source manifest validation, audio quality/SNR/clipping filtering, transcription confidence gating, and zero-leakage session-isolated splits. |
| **Inference Pipelines** | [`test_longform.py`](tests/test_longform.py) | Paragraph/sentence-bounded chunking, crossfaded pause stitching, `-16.0 LUFS` mastering, and WAV/MP3 export. |
| **FastAPI Endpoints & Tooling** | [`test_api.py`](tests/test_api.py), [`test_colab_notebook.py`](tests/test_colab_notebook.py), [`test_lightning_mcp_server.py`](tests/test_lightning_mcp_server.py) | FastAPI synthesis/job lifecycle endpoints, Colab training notebook guardrails, and Lightning MCP server integration. |

---

## Documentation Index

- **Research Reports:** [`MODEL_SELECTION.md`](research/MODEL_SELECTION.md) · [`DATASET_REPORT.md`](research/DATASET_REPORT.md) · [`TRAINING_REPORT.md`](research/TRAINING_REPORT.md) · [`MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md)
- **Engineering Docs:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`DATASET_PIPELINE.md`](docs/DATASET_PIPELINE.md) · [`DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`LICENSING_AND_CONSENT.md`](docs/LICENSING_AND_CONSENT.md)
- **Cloud Training Notebook:** [`notebooks/Google_Colab_TTS_Training.ipynb`](notebooks/Google_Colab_TTS_Training.ipynb)
