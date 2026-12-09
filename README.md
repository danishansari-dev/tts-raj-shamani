# Raj Shamani Neural Text-to-Speech (TTS) System

A full-stack, single-speaker neural Text-to-Speech system fine-tuned on authorized voice recordings of **Raj Shamani** for long-form YouTube narration across **English**, **Hindi**, and **Hinglish**, powered by **`openbmb/VoxCPM2`** (Apache-2.0), a **FastAPI** orchestration backend, and a **React + Vite + Tailwind** Studio web application.

---

## Key Verified Deliverables & Status

| Phase | Status | Summary |
|---|---|---|
| **P0–P1 Research & Architecture** | Completed | Selected `openbmb/VoxCPM2` over CosyVoice, F5-TTS, Chatterbox, and OpenVoice ([`research/MODEL_SELECTION.md`](research/MODEL_SELECTION.md)). |
| **P2–P4 Dataset Curation** | Completed (Colab T4) | 32 authorized sources -> **884 verified clips (`3.847 hours`, 48 kHz, `35.48 dB` mean SNR, `0.6869` ECAPA sim)** across English (707), Hinglish (143), Hindi (32), Urdu-script (2) ([`research/DATASET_REPORT.md`](research/DATASET_REPORT.md)). |
| **P5 Pretrained Baseline** | Completed (Colab T4) | 14-prompt zero-shot benchmark: **`0.0778` WER**, **`0.0547` CER**, **`0.5874` ECAPA-SIM**, **`2.0469x` RTF**, **`32.44 dB` SNR** ([`research/MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md)). |
| **P6 LoRA Fine-Tuning** | Completed (Kaggle T4) | Completed **150-step** LoRA fine-tuning (`3.04 hrs`, `return_code=0`, `val loss/total=0.9419` best at step 100); `69.0 MB` adapter saved to `checkpoints/voxcpm2_raj_shamani_lora/` ([`research/TRAINING_REPORT.md`](research/TRAINING_REPORT.md)). |
| **P7 Fine-Tuned Evaluation** | Completed (Kaggle T4) | 14-prompt LoRA eval: **`0.7070` ECAPA-SIM (+20.4% vs `0.5874` baseline)**, `0.1115` WER, `0.0869` CER, `2.3614x` RTF, `26.84 dB` SNR ([`research/MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md)). |
| **P9 Full-Stack Studio** | Completed | FastAPI backend (`src/api/app.py`), long-form paragraph synthesizer (`src/inference/longform_synthesizer.py`), and React/Vite/Tailwind UI (`frontend/`). |
| **P10 Packaging & Docs** | Completed | Multi-stage `Dockerfile`, `docker-compose.yml`, Colab master notebook (`notebooks/Google_Colab_TTS_Training.ipynb`), and architecture/deployment docs. |

---

## Repository Layout

```text
tts-raj-shamani/
├── configs/                  # Data, training, inference, and 14-prompt eval YAML configs
├── dataset/                  # Manifests, split CSVs/JSONLs, review queues, and metadata
├── docs/                     # Architecture, dataset pipeline, deployment, and licensing docs
├── experiments/              # Dataset stats, baseline audio/metrics, and MOS listening sheet
├── frontend/                 # React + TypeScript + Vite + Tailwind Studio UI
├── notebooks/                # 17-section Google Colab master training & eval notebook
├── research/                 # Model selection, dataset, evaluation, and training reports + plots
├── src/
│   ├── api/                  # FastAPI server & Pydantic schemas
│   ├── data_collection/      # Authorized RSS/audio discovery and extraction
│   ├── dataset_validation/   # Session-isolated splits & EDA plot generation
│   ├── diarization/          # VAD, multi-speaker isolation, and ECAPA verification
│   ├── evaluation/           # Whisper large-v3 WER/CER, ECAPA-SIM, SNR, and prosody eval
│   ├── inference/            # VoxCPM2 local/remote engine & long-form paragraph stitcher
│   ├── training/             # Baseline benchmark & LoRA launcher with activation checkpointing
│   └── transcription/        # faster-whisper large-v3 transcription & quality filtering
├── tests/                    # Automated pytest test suite
├── Dockerfile                # Multi-stage Node + Python/FastAPI + ffmpeg production image
└── docker-compose.yml        # Containerized Studio deployment configuration
```

---

## Quick Start (Local Studio + API)

### 1. Backend API
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Development / Production Build
```powershell
cd frontend
npm install
npm run build
```
Once `frontend/dist` is built, FastAPI serves the Studio UI directly at `http://localhost:8000`.

### 3. Docker Compose
```powershell
docker compose up --build
```

### 4. Resuming GPU Training / Remote Inference on Google Colab
All GPU-heavy ML operations run on Google Colab via [`notebooks/Google_Colab_TTS_Training.ipynb`](notebooks/Google_Colab_TTS_Training.ipynb) backed by `MyDrive/Raj_Shamani_TTS/`. See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) and [`research/TRAINING_REPORT.md`](research/TRAINING_REPORT.md) for step-by-step instructions.
