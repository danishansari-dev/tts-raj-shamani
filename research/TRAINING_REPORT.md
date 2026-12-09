# Training & Engineering Report

## 1. Training Environment & Hardware Telemetry

All machine learning and GPU workloads were executed exclusively on **Google Colab** (NVIDIA Tesla T4, 15,360 MiB VRAM, 12.67 GB system RAM), preserving the local workstation strictly for code development, FastAPI/React orchestration, and lightweight testing.

- **Base Model:** `openbmb/VoxCPM2` (Apache-2.0)
- **Training Dataset:** `dataset/splits/voxcpm_train.jsonl` (`671` segments) & `dataset/splits/voxcpm_val.jsonl` (`118` segments), zero session leakage with `dataset/splits/test.csv` (`95` segments).
- **Persistent Storage:** `MyDrive/Raj_Shamani_TTS/` on Google Drive.

---

## 2. LoRA Configuration (`configs/training_config.yaml`)

- **LoRA Rank (`r`):** `32`, **Alpha (`alpha`):** `16`, **Dropout:** `0.05`
- **Target Modules:** `enable_lm=True`, `enable_dit=True`, `enable_proj=False`
- **Precision & Optimizer:** `fp16` / `bf16` mixed precision (`grad_accum_steps=8`, `lr=1e-4`, `warmup_steps=100`, `max_steps=2000`, `save_interval=250`)

---

## 3. Engineering Diagnostics & Memory Fixes (Verified on Colab T4)

Running `openbmb/VoxCPM2` LoRA training inside Colab Free's tight `12.67 GB` system RAM and `15,360 MiB` VRAM envelope uncovered two real bottlenecks that were diagnosed and resolved in `src/training/run_voxcpm_train.py` and `notebooks/Google_Colab_TTS_Training.ipynb`:

### 3.1 System RAM OOM (`rc=-9` SIGKILL)
- **Symptom:** Training subprocess exited immediately with `rc=-9` when system RAM hit `12.03 / 12.67 GB` during dataset tokenization and multi-worker DataLoader spawning.
- **Root Cause:** Multiple DataLoader workers + dataset preprocessing workers duplicated model/tokenizer memory inside forked processes.
- **Fix:** Set `num_workers=0` and `preprocessing_num_workers=1` in a clean runtime session, lowering peak system RAM usage to `4.68 / 12.67 GB`.

### 3.2 CUDA OOM in `MiniCPMModel.forward` (`18.00 MiB` short)
- **Symptom:** Forward pass activations pushed T4 VRAM past the 15 GB ceiling (`18.00 MiB` allocation failure inside `MiniCPMModel.forward`).
- **Root Cause:** Without activation checkpointing, intermediate transformer layer activations across the 2B-parameter LM backbone exceeded 14.56 GB allocatable VRAM.
- **Fix:** Injected `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` on `MiniCPMModel` decoder layers inside the training launcher and exported `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Verified Result:** Peak VRAM dropped to **`11.58 / 14.56 GB` (`11,857 / 15,360 MiB`)** at `100%` GPU utilization and `4.68 / 12.67 GB` system RAM, successfully writing the initial `step_0000000` checkpoint.

---

## 4. Completed LoRA Training Run (Kaggle GPU T4 x2)

After Colab Free's T4 quota disconnected Run 2 at `step_0000030` (saved in `MyDrive/Raj_Shamani_TTS/`), the full 150-step Experiment 2 LoRA training completed end-to-end on **Kaggle GPU** (`Tesla T4`, `14.56 GB` VRAM, CUDA `13.0`, `bf16` mixed precision):

- **Training Duration (`experiments/voxcpm2_raj_lora/run_summary.json`):** `10,946.23s` (**3.04 hours**), `return_code: 0`
- **Steps Completed:** `150` steps (`4.175131` epochs at step 149) with `max_batch_tokens=1024`, `grad_accum_steps=16`, `num_workers=0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `MiniCPMModel.forward` activation checkpointing.
- **Training & Validation Loss Progression (`checkpoints/voxcpm2_raj_lora/train.log`):**
  - `step 0`: `train loss/diff=0.982036`, `loss/stop=0.044266` | `val loss/total=0.989415`
  - `step 50`: `train loss/diff=0.931825`, `loss/stop=0.002191` | `val loss/total=0.962085`
  - `step 100`: `train loss/diff=1.027135`, `loss/stop=0.021516` | `val loss/total=0.941913`
  - `step 149`: `train loss/diff=0.972959`, `loss/stop=0.031841` | `val loss/total=0.950565`
- **Exported Adapter Artifacts:**
  - `checkpoints/voxcpm2_raj_lora/latest/` (`lora_weights.safetensors`, `lora_config.json`, `training_state.json`)
  - `checkpoints/voxcpm2_raj_shamani_lora/` (`lora_weights.safetensors` `69.0 MB` — active inference path in `configs/inference_config.yaml`)
