# Project Status — Raj Shamani Neural TTS

**Last Updated:** 2026-12-08  
**Execution Strategy:** **Colab-First ML Compute** (ALL ML/GPU tasks run on Google Colab; local Windows machine strictly handles code, lightweight `pytest`, API orchestration, and docs).  
**Selected Architecture:** **VoxCPM2** (`openbmb/VoxCPM2`, 2B, Apache-2.0)

---

## Milestone Tracker

| Phase | Milestone | Status | Observed Results & Artifacts |
|---|---|---|---|
| **P0** | Technical Research & Model Selection | **Completed** | Benchmarked VoxCPM2, CosyVoice 2/3, F5-TTS/IndicF5, Chatterbox ML V3, OpenVoice V2 in [`research/MODEL_SELECTION.md`](research/MODEL_SELECTION.md). Selected **VoxCPM2** (Apache-2.0, native Hindi+English, 48 kHz AudioVAE V2, first-party LoRA & SFT). |
| **P1** | Compute & Environment Inspection | **Completed** | Colab T4 verified (`Tesla T4`, `14.56 GB` VRAM, CUDA `13.0`, PyTorch `2.14.1+cu130`, `Python 3.13.16`, `12.67 GB` RAM, `112.64 GB` disk). Local GTX 1650 excluded from ML training. |
| **P2** | Authorized Source Discovery & Acquisition | **Completed** | **657** cataloged sources in [`dataset/source_manifest.csv`](dataset/source_manifest.csv); acquired & extracted **32** authorized episodes (31 solo RSS + multi-speaker `RSS_FO435`) on Colab (`32 processed, 0 failed`). |
| **P3** | Speaker Isolation & Quality Filtering | **Completed** | Isolated **921 verified single-speaker segments (`241.9 min` / `4.03 hrs`)** across 32 sources; `215` quarantined to [`dataset/review_queue.csv`](dataset/review_queue.csv); `746` rejected in [`dataset/rejected/rejection_log.csv`](dataset/rejected/rejection_log.csv) (incl. guest filtering on `RSS_FO435`). |
| **P4** | Transcription, Splits & Dataset Report | **Completed** | Transcribed `921/921` clips on Colab T4 using `faster-whisper large-v3` (`float16`, `beam_size=2`, `temperature=[0.0, 0.2]`): **`884` approved (`230.83 min` / `3.847 hrs`, 100% completeness, `35.48 dB` mean SNR, `0.6869` mean ECAPA similarity)**, `9` review, `28` rejected. Built zero-leakage session splits (`671 train / 118 val / 95 test`) + 5 PNG plots + [`research/DATASET_REPORT.md`](research/DATASET_REPORT.md) + [`experiments/dataset_stats.json`](experiments/dataset_stats.json). |
| **P5** | Pretrained Baseline Benchmarking (Exp 1) | **Completed** | Generated all **14 fixed prompts** (`configs/eval_prompts.yaml`, 9 categories: English, Hindi, Hinglish, tech, questions, numbers/dates, storytelling, YouTube long-form) via `openbmb/VoxCPM2` zero-shot on Colab T4 (`4.95 GB` load / `5.48 GB` peak VRAM). Objective eval (`experiments/baseline/baseline_eval_metrics.json`): **`mean WER = 0.0778`**, **`mean CER = 0.0547`**, **`mean ECAPA similarity = 0.5874`**, **`mean RTF = 2.0469`**, **`mean SNR = 32.44 dB`**. |
| **P6** | Model Fine-Tuning (VoxCPM2 LoRA — Exp 2) | **Completed** | Completed **150-step** LoRA fine-tuning (`4.18` epochs, `10,946.23s` / `3.04 hrs`, `return_code=0`) on Kaggle Tesla T4 (`14.56 GB` VRAM, CUDA `13.0`, `bf16`) with `MiniCPMModel.forward` activation checkpointing and `max_batch_tokens=1024`. Validation loss improved from `0.989415` (`step 0`) to `0.941913` (`step 100`) / `0.950565` (`step 149`). Downloaded trained `69.0 MB` `lora_weights.safetensors` into [`checkpoints/voxcpm2_raj_shamani_lora/`](checkpoints/voxcpm2_raj_shamani_lora/). |
| **P7** | Fine-Tuned Evaluation (Exp 3) | **Completed** | Evaluated `step_0000150` LoRA checkpoint across all 14 prompts on Kaggle GPU (`experiments/lora/lora_eval_metrics.json`): **ECAPA speaker similarity jumped from `0.5874` (baseline) to `0.7070` (+20.4%)**, matching Raj Shamani's dataset self-similarity (`0.6869`), with `mean_wer=0.1115`, `mean_cer=0.0869`, `mean_rtf=2.3614x`, `mean_snr_db=26.84 dB`. See [`research/MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md). |
| **P8** | Long-Form Speech Generation | **Code & Unit Tests Ready** | Chunking, pause/crossfade, `-16 LUFS` mastering, WAV/MP3 export tested (`tests/test_longform.py`). |
| **P9** | Inference API & Web UI | **Completed** | FastAPI backend (`src/api/app.py`, `src/api/schemas.py`, `tests/test_api.py`) + React/Vite/Tailwind Studio UI (`frontend/src/App.tsx`, `frontend/dist/`) with single/batch narration, audio playback, WAV/MP3 export, and paragraph-level regeneration. |
| **P10** | Documentation & Packaging | **Completed** | `Dockerfile`, `docker-compose.yml`, `README.md`, [`research/MODEL_EVALUATION.md`](research/MODEL_EVALUATION.md), [`research/TRAINING_REPORT.md`](research/TRAINING_REPORT.md), [`experiments/mos_listening_sheet.csv`](experiments/mos_listening_sheet.csv), and `docs/{ARCHITECTURE,DATASET_PIPELINE,DEPLOYMENT,LICENSING_AND_CONSENT}.md`. |

---

## Key Observed Technical Findings

1. **Whisper Model Selection (`medium` vs `large-v3-turbo` vs `large-v3`):** Empirical benchmark on Hinglish clips proved `medium` produced cross-script hallucinations (`avg_logprob -2.73`) and `large-v3-turbo` translated Hindi clauses into English, while `large-v3` (`beam_size=2`, `temperature=[0.0, 0.2]`) preserved exact Devanagari + English code-switching (`avg_logprob -0.09` to `-0.25`).
2. **T4 VRAM & RAM Optimization for VoxCPM2 LoRA:** Without activation checkpointing, `MiniCPMModel.forward` hit an `18.00 MiB` CUDA OOM at `14.45 / 14.56 GiB` even at `max_batch_tokens=1024`. Adding `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` in `minicpm4/model.py`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `num_workers=0` lowered VRAM to **`11,857 / 15,360 MiB`** and CPU RAM to **`4.68 / 12.67 GB`**, updated in [`notebooks/Google_Colab_TTS_Training.ipynb`](notebooks/Google_Colab_TTS_Training.ipynb).
