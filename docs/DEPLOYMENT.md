# Deployment Guide

## 1. Local Development Deployment

### Prerequisites
- Python 3.11+ with `.venv` activated
- Node.js 20+ (for building `frontend/dist`)
- `ffmpeg` installed on `PATH`

### Start the Full-Stack Studio
```powershell
cd frontend
npm install
npm run build
cd ..
.\.venv\Scripts\Activate.ps1
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

---

## 2. Docker Deployment

Build and launch the containerized Studio service:
```powershell
docker compose up --build
```
The multi-stage `Dockerfile` builds `frontend/dist` with Node 22 and packages the Python 3.11 FastAPI runtime with `ffmpeg` and `libsndfile1`.

### Connecting a Remote Colab / Cloud GPU Worker
When running the API locally or in Docker without a local CUDA GPU:
1. Launch a GPU inference worker on Google Colab (or a cloud GPU VM) exposing a synthesis endpoint.
2. Set `TTS_REMOTE_WORKER_URL=https://<worker-endpoint>` in your environment or `.env` file before running `docker compose up`.

---

## 3. Google Colab Training Deployment
Use [`notebooks/Google_Colab_TTS_Training.ipynb`](../notebooks/Google_Colab_TTS_Training.ipynb) on a T4 (15 GB), L4 (24 GB), or A100 (40 GB) runtime:
- Persistent artifacts are stored in `MyDrive/Raj_Shamani_TTS/`.
- `src/training/run_voxcpm_train.py` enables activation checkpointing (`use_reentrant=False`) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to fit LoRA fine-tuning within 15 GB T4 VRAM.
- After training completes, place the exported LoRA directory at `checkpoints/voxcpm2_raj_shamani_lora` (matching `configs/inference_config.yaml`).
