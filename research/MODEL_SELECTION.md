# Model Selection & Comparative Technical Research

**Project:** Single-Speaker Neural Text-to-Speech (TTS) Model — Authorized Voice Adaptation (Raj Shamani)  
**Phase:** P0 — Research and Model Selection  
**Date:** 2026-12-08  

---

## 1. Executive Summary

Five open-source neural TTS architectures were evaluated against the project's core requirements: **natural conversational prosody**, **high speaker similarity**, **Hindi + English + Hinglish (code-switched) support**, **first-party fine-tuning/LoRA workflows**, **long-form YouTube narration suitability**, **compute feasibility**, **active maintenance**, and **commercial-compatible licensing**.

| Candidate | Primary Selected? | Verdict |
|---|---|---|
| **VoxCPM2** (`OpenBMB/VoxCPM`) | **Yes (Primary Architecture)** | Only actively maintained, commercially permissive (**Apache-2.0** code & weights) model with **native Hindi + English support**, **48 kHz** output, **first-party official LoRA & SFT scripts**, and top-tier speaker similarity (**85.6% HI / 85.4% EN** on Minimax-MLS). |
| **F5-TTS / IndicF5** (`SWivid/F5-TTS`, `ai4bharat/IndicF5`) | **Secondary Baseline (Empirical Comparison)** | Official `F5-TTS` weights carry **CC-BY-NC-4.0** (non-commercial) and lack native Hindi. `ai4bharat/IndicF5` is **MIT** and strong on Indic languages, but focuses on 11 Indic languages rather than native bilingual EN+HI, outputs **24 kHz**, requires strict `ref_text` alignment, and lacks first-party LoRA. |
| **CosyVoice 2 / Fun-CosyVoice 3.0** (`FunAudioLLM/CosyVoice`) | **Rejected (No Native Hindi)** | Strong streaming (`~150 ms` latency) and **Apache-2.0** license, but official `CosyVoice2-0.5B` and `Fun-CosyVoice3-0.5B-2512` cover 9 languages **without Hindi**. Third-party Hindi forks carry restrictive research-only licenses. |
| **Chatterbox / Multilingual V3** (`resemble-ai/chatterbox`) | **Rejected as Primary (Archived)** | Supports Hindi & English under **MIT**, with community LoRA (`chatterbox-indic-lora`), **but officially retired and archived in August 2026**, embeds mandatory **PerTh** audio watermarks, and lacks official training/LoRA scripts. |
| **OpenVoice V2** (`myshell-ai/OpenVoice`) | **Rejected (No Native Hindi / No End-to-End FT)** | **MIT** license, fast tone-color conversion, **but natively supports only 6 languages (EN, ES, FR, ZH, JP, KO) — no Hindi**, and does not provide end-to-end single-speaker acoustic/prosody fine-tuning scripts. |

> **Important Methodological Note:** Documentation claims of "multilingual" support do not guarantee natural **Hinglish** (Devanagari/Romanized Hindi-English code-switching) prosody. Per project requirements, **P5 (Baseline Benchmarking)** will independently test English, Hindi, and Hinglish prompts on the selected `VoxCPM2` base model (and compare empirically against an MIT-licensed secondary reference such as `IndicF5` where hardware permits) before and after LoRA fine-tuning.

---

## 2. Detailed Architecture & Capability Comparison

### 2.1 Comprehensive Comparison Matrix

| Dimension | **VoxCPM2** (`OpenBMB/VoxCPM`) | **CosyVoice 2 / 3.0** (`FunAudioLLM/CosyVoice`) | **F5-TTS / IndicF5** (`SWivid/F5-TTS`, `ai4bharat/IndicF5`) | **Chatterbox Multilingual V3** (`resemble-ai/chatterbox`) | **OpenVoice V2** (`myshell-ai/OpenVoice`) |
|---|---|---|---|---|---|
| **Parameters** | **2B** (VoxCPM1.5: 0.8B) | **0.5B** (`Fun-CosyVoice3-0.5B-2512`) | **~0.3B** (`F5TTS_v1_Base`) / **0.33B** (`IndicF5`) | **0.5B** (Turbo: 350M EN-only; Nano: 110M EN-only) | Lightweight converter + VITS2/MeloTTS base |
| **Core Architecture** | Tokenizer-free continuous-latent diffusion autoregressive (`LocEnc -> TSLM (MiniCPM-4) -> RALM -> LocDiT CFM + AudioVAE V2`) | Qwen-based LM generating discrete semantic tokens + chunk-aware causal flow-matching decoder | Non-autoregressive Diffusion Transformer (DiT + ConvNeXt V2) with Conditional Flow Matching (CFM) on mel-spectrograms | 0.5B Llama-based T3 token generator + S3Gen flow-matching decoder | Tone color converter decoupled from base TTS (MeloTTS / VITS2) |
| **Audio Sample Rate** | **48 kHz** (asymmetric 16 kHz encode -> 48 kHz decode) | 22.05 / 24 kHz | 24 kHz (Vocos / BigVGAN) | 24 kHz | 22.05 / 24 kHz |
| **Training Methodology** | End-to-end continuous latent prediction (`loss/diff` + `loss/stop`) with CFG (`training_cfg_rate=0.1`); >2M hours multilingual data | Two-stage supervised semantic token LM + flow-matching + RL post-training (`Fun-CosyVoice3-0.5B-2512_RL`) | Flow matching infilling objective over masked speech segments with Sway Sampling | Autoregressive speech token prediction + flow-matching mel reconstruction + **PerTh** neural watermark | Multi-speaker adversarial tone-color disentanglement |
| **Official Fine-Tuning Support** | **Yes (First-party)**: `scripts/train_voxcpm_finetune.py` (JSONL manifests, TensorBoard, auto-resume, signal checkpointing) | **Partial**: Full SFT & GRPO examples (`examples/libritts`), complex pipeline (`ttsfrd`/`wetext`) | **Yes (Full FT)**: `train.py` / `finetune_gradio.py` via Accelerate | **No official training scripts** in upstream repo | **No** built-in tone-converter training script (separate MeloTTS training required) |
| **LoRA Support** | **Yes (First-party)**: `conf/voxcpm_v2/voxcpm_finetune_lora.yaml`, LM + DiT LoRA (`r=32–64`), hot-swap API (`load_lora`, `unload_lora`) | Community PEFT/LoRA scripts only | Community PEFT repo only (`f5-tts-lora-finetuning`) | Community PEFT + Brahmic warm-start only (`chatterbox-indic-lora`) | Not applicable (embedding-based zero-shot) |
| **Speaker Adaptation** | Isolated reference channel + continuation (`Ultimate Cloning`), `Controllable Cloning`, and single-speaker LoRA (~98% of full-FT similarity) | Zero-shot prompt cloning + SFT | Zero-shot in-context continuation (sensitive to exact `ref_text` & 3–10s prompt duration) | Zero-shot prompt cloning + `Single Language Pack` (`Chatterbox-Multilingual-hi`) | Instant zero-shot tone color transfer (`se_extractor`) |
| **Hindi Support** | **Native (30 languages)** — supported out-of-the-box without language tags | **Not native** in official base models (9 languages: ZH, EN, JA, KO, DE, ES, FR, IT, RU) | `F5-TTS`: No; **`IndicF5`: Native** (11 Indian languages, 1,417 hrs) | **Native** (23+ languages, plus `Chatterbox-Multilingual-hi`) | **Not native** (V2 supports EN, ES, FR, ZH, JP, KO) |
| **English Support** | **Native** (Seed-TTS-eval EN WER: `1.84%`, SIM: `75.3%`; Minimax-MLS EN WER: `2.289%`, SIM: `85.4%`) | **Native** (CosyVoice3-RL EN WER: `1.68%`, SIM: `69.5%`) | `F5-TTS`: Native (EN WER: `2.00%`, SIM: `67.0%`); `IndicF5`: Indian-English loanwords | **Native** (EN + Indian accent via reference audio) | **Native** |
| **Hinglish (Code-Switching)** | Supported via unified tokenizer-free text path; zero-shot Hindi/Hinglish pronunciation requires fine-tuning verification | Requires custom SFT/data mixing | `IndicF5-Hinglish` community variants (OpenSLR-104) show code-switching requires unified Devanagari/Latin vocab tuning | Community `chatterbox-indic-lora` uses grapheme expansion; base mixes scripts unevenly | Weak without custom Hindi base TTS |
| **Dataset Requirements** | 5–50 clean clips (5–10 min minimum) for LoRA voice cloning; 50–500 clips for domain/accent adaptation; 3–30 s clips, trailing silence `<0.5 s` | Larger SFT corpora typically needed to avoid forgetting or add Hindi | Requires exact `audio_file\|text` pairs + custom `vocab.txt` for mixed scripts | Community LoRA: ~hours of target language data for script adaptation | Single short reference clip (no multi-hour adaptation workflow) |
| **VRAM (Inference)** | **~8 GB** (VoxCPM2); ~6 GB (VoxCPM1.5) | ~4–6 GB | ~6–8 GB | ~6 GB (Turbo) / ~10–16 GB (Multilingual 0.5B) | ~2–4 GB |
| **VRAM (Training / LoRA)** | **~20 GB LoRA** (`batch_size=16`, `max_batch_tokens=8192`; tunable with `batch_size=1` / lower `max_batch_tokens`), **~40 GB Full SFT** | ~16–24 GB (LoRA/SFT) | **12–16 GB** (small batch) to **24 GB** (full FT) | ~10–16 GB (community LoRA) | N/A (converter frozen) |
| **Inference Speed (RTF)** | **~0.30** PyTorch / **~0.13** Nano-vLLM on RTX 4090 (also `vLLM-Omni` & `llama.cpp-omni`) | **<0.3–0.5** (~150 ms streaming first-packet) | **~0.1467** PyTorch / **~0.0402** TRT-LLM on L20 | Fast on Turbo (1-step decoder); standard 0.5B slower | Very fast (<0.1 on GPU) |
| **Code License** | **Apache-2.0** | **Apache-2.0** | **MIT** | **MIT** | **MIT** |
| **Pretrained Weights License** | **Apache-2.0** (commercial-ready) | **Apache-2.0** (third-party Hindi forks e.g. Dhee may be research-only) | `F5-TTS`: **CC-BY-NC-4.0** (Emilia non-commercial!); `IndicF5`: **MIT** | **MIT** (with mandatory PerTh watermark) | **MIT** |
| **Maintenance Status (Dec 2026)** | **Active** (VoxCPM2 released Apr 2026; technical report Jun 2026; active ecosystem) | **Active** (Fun-CosyVoice 3.0 Dec 2025; vLLM & TRT-LLM support) | **Active** (`F5-TTS` v1 Mar 2025; `IndicF5` by AI4Bharat) | **Retired / Archived (Aug 2026)** — no longer maintained by Resemble AI | **Low activity / Mature** (V2 released Apr 2024) |

---

## 3. Published Benchmark Data & Critical Nuances

### 3.1 Seed-TTS-eval & CV3-eval (from `OpenBMB/VoxCPM` and `FunAudioLLM/CosyVoice` official repositories)

| Model | Params | `test-EN` WER ↓ | `test-EN` SIM ↑ | `test-ZH` CER ↓ | `test-ZH` SIM ↑ | `test-Hard` CER ↓ | `test-Hard` SIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| F5-TTS | 0.3B | 2.00% | 67.0% | 1.53% | 76.0% | 8.67% | 71.3% |
| CosyVoice 2 | 0.5B | 3.09% | 65.9% | 1.38% | 75.7% | 6.83% | 72.4% |
| Fun-CosyVoice3-0.5B-2512_RL | 0.5B | **1.68%** | 69.5% | **0.81%** | 77.4% | **5.44%** | 75.0% |
| **VoxCPM2** | 2B | 1.84% | **75.3%** | 0.97% | **79.5%** | 8.13% | **75.3%** |

### 3.2 Multilingual & Hindi Benchmarks (`MiniMax-MLS-test` & Internal 30-Language ASR Eval)

From OpenBMB's published evaluation tables (`OpenBMB/VoxCPM` README):

- **MiniMax-MLS-test Speaker Similarity (SIM ↑):**
  - **English:** VoxCPM2 **85.4%** vs. FishAudio S2 (79.7%), Qwen3-TTS (77.5%), Minimax (75.6%), ElevenLabs (61.3%).
  - **Hindi:** VoxCPM2 **85.6%** vs. FishAudio S2 (82.1%), Minimax (81.8%), ElevenLabs (73.0%).
- **MiniMax-MLS-test Zero-Shot WER (↓) — Important Caveat:**
  - **English:** VoxCPM2 **2.289%** (competitive with Minimax `2.164%` and ElevenLabs `2.339%`).
  - **Hindi:** VoxCPM2 **19.699%** vs. FishAudio S2 `14.640%`, Minimax `6.962%`, ElevenLabs `5.827%`.
- **Internal 30-Language ASR Benchmark (500 samples/lang, evaluated via Gemini 3.1 Flash Lite ASR):**
  - **English WER:** **0.42%**
  - **Hindi CER:** **0.79%**

**Engineering Interpretation:**  
The contrast between VoxCPM2's **0.79% internal Hindi CER** / **85.6% Hindi SIM** and its **19.699% zero-shot MiniMax-MLS Hindi WER** demonstrates a critical engineering truth: **zero-shot cross-lingual synthesis on Hindi can suffer accent/pronunciation instability depending on prompt alignment and domain**, whereas **speaker- and domain-adapted fine-tuning (LoRA on curated Raj Shamani Hindi/English/Hinglish recordings)** is essential to stabilize pronunciation, conversational cadence, and code-switching fidelity.

---

## 4. Candidate-by-Candidate Deep Dive

### 4.1 VoxCPM2 (`OpenBMB/VoxCPM`) — **Selected Primary**
- **Strengths:**
  - **Tokenizer-free continuous latent modeling:** Avoids information loss from discrete VQ/FSQ audio codebooks, producing markedly higher speaker similarity and prosodic continuity for long-form storytelling and podcast-style narration.
  - **Native 48 kHz studio output via AudioVAE V2:** Asymmetric 16 kHz encoder + 48 kHz decoder achieves broadcast-grade YouTube narration quality without external super-resolution models.
  - **Native Hindi + English support:** Included in the 30 supported languages without requiring language ID tags.
  - **First-party LoRA + SFT pipeline:** `scripts/train_voxcpm_finetune.py` includes built-in TensorBoard audio logging, duration-aware batch filtering (`max_batch_tokens`), signal-safe checkpointing (`SIGTERM`/`SIGINT`), auto-resume from `latest/`, and hot-swappable LoRA adapters (`load_lora`, `unload_lora`, `set_lora_enabled`).
  - **Commercial licensing:** Apache-2.0 across both code and weights (`openbmb/VoxCPM2`).
  - **Serving ecosystem:** Official support in `vLLM-Omni`, `Nano-vLLM-VoxCPM` (`RTF ~0.13` on RTX 4090), and `llama.cpp-omni` (GGUF).
- **Risks & Mitigations:**
  - **VRAM requirement (~20 GB default LoRA):** Exceeds local GTX 1650 (4 GB) and is tight on free Colab T4 (16 GB). *Mitigation:* Tune `batch_size=1`, `max_batch_tokens=2048–4096` for T4 smoke tests, and run full LoRA training on a 24 GB GPU (e.g., Lightning AI L4/A10G/RTX 4090) after user approval if paid credits are needed.
  - **Sample rate trap in training config:** AudioVAE V2 encoder expects `sample_rate: 16000` in YAML even though `out_sample_rate: 48000`. Must enforce `sample_rate: 16000` in `configs/training_config.yaml` (verified in `train_voxcpm_finetune.py` lines 110–114).
  - **Overfitting / runaway silence:** Mitigated by trimming trailing silences `< 0.5 s`, preserving `training_cfg_rate=0.1` and `weight_decay=0.01`, evaluating checkpoints every `save_interval`, and stopping around 1–3 epochs.

### 4.2 CosyVoice 2 / Fun-CosyVoice 3.0 (`FunAudioLLM/CosyVoice`)
- **Why not selected:** Official open-weight models (`CosyVoice2-0.5B`, `Fun-CosyVoice3-0.5B-2512`) support 9 languages and explicitly omit **Hindi**. Teaching an LLM-based discrete speech-token model an unseen language + code-switched Hinglish from scratch requires large-scale multi-hundred-hour SFT data and risks catastrophic forgetting; third-party Indic checkpoints (e.g., `dhee-pravega-tts`) introduce restrictive research-only licenses.

### 4.3 F5-TTS (`SWivid/F5-TTS`) & IndicF5 (`ai4bharat/IndicF5`)
- **Why not selected as primary (retained as P5 reference baseline):**
  - Upstream `F5-TTS` pretrained weights are **CC-BY-NC-4.0 (Non-Commercial)** due to the Emilia training corpus, violating commercial readiness for automated YouTube monetization/production.
  - `ai4bharat/IndicF5` is **MIT-licensed** and strong for 11 Indian languages, making it a valuable open **P5 comparison baseline** for Hindi/Hinglish pronunciation, **but**: (a) it outputs 24 kHz vs. 48 kHz, (b) it lacks first-party LoRA fine-tuning and depends on exact `ref_text` continuation at inference, and (c) its primary training corpus is Indian regional languages rather than native global English + Hindi bilingual synthesis.

### 4.4 Chatterbox (`resemble-ai/chatterbox`)
- **Why not selected:** Despite MIT licensing, Hindi support (`Chatterbox-Multilingual-hi`), and community Indic LoRA recipes, Resemble AI **officially retired and archived Chatterbox in August 2026** (no maintenance, updates, or upstream training scripts). Additionally, every generated waveform embeds Resemble AI's **PerTh** neural watermark by default.

### 4.5 OpenVoice V2 (`myshell-ai/OpenVoice`)
- **Why not selected:** Natively supports only 6 languages (no Hindi), operates as a tone-color converter over MeloTTS/VITS2 rather than an end-to-end single-speaker neural TTS model, and provides no built-in fine-tuning script for adapting pronunciation, cadence, or Hinglish prosody to a target speaker.

---

## 5. Final Selection Rationale & Implementation Plan

**Decision:** Select **VoxCPM2 (`openbmb/VoxCPM2`)** as the primary neural TTS architecture for LoRA single-speaker adaptation and long-form narration, while using **IndicF5 (`ai4bharat/IndicF5`, MIT)** as an optional empirical comparison point during **P5 Baseline Benchmarking** on Hindi/Hinglish prompts if T4 GPU capacity permits.

**Weighted Evaluation Summary (1–5 scale, 5 = best):**

| Criterion | VoxCPM2 | IndicF5 / F5-TTS | CosyVoice 3.0 | Chatterbox ML V3 | OpenVoice V2 |
|---|---:|---:|---:|---:|---:|
| Natural Voice Quality & Sample Rate | **5** (48 kHz) | 4 (24 kHz) | 4.5 (24 kHz) | 4 (24 kHz) | 3 (24 kHz) |
| Speaker Similarity | **5** | 4 | 4.5 | 4 | 3.5 |
| Hindi Pronunciation | **4** (fine-tunable) | **4.5** (IndicF5) | 2 (not native) | 4 | 1.5 (not native) |
| English Pronunciation | **5** | 3.5 (IndicF5) / 4.5 (F5) | **5** | 4.5 | 4.5 |
| Hinglish Code-Switching | **4** (to benchmark) | 4 (with vocab FT) | 2 | 3.5 | 2 |
| First-Party Fine-Tuning & LoRA | **5** (official LM+DiT LoRA) | 3 (full FT / 3rd-party LoRA) | 3.5 (SFT / 3rd-party LoRA) | 2.5 (community LoRA) | 1.5 (none) |
| Commercial License | **5** (Apache-2.0) | 5 (IndicF5 MIT) / 1 (F5 NC) | 5 (Apache-2.0) | 5 (MIT) | 5 (MIT) |
| Maintenance & Ecosystem | **5** (Active 2026) | 4.5 | 5 | 1 (Archived Aug 2026) | 3 |

---

## 6. Compute Infrastructure Gap Analysis

Local workstation inspection (`2026-12-08`) identified:
- **CPU / RAM:** Windows 11, Python 3.11.9, **7.68 GB physical RAM**, `C:` has `~1.2–2.2 GB` free, `D:` has `~40.8 GB` free.
- **Local GPU:** NVIDIA GeForce **GTX 1650 (4 GB VRAM)**, installed `torch` CPU-only (`cuda_available: False`, no `nvcc`).

**Conclusion:** Local hardware is suitable for **P2–P4** (source discovery, `yt-dlp`/FFmpeg audio extraction, Silero VAD, CPU/small-model Whisper transcription, and dataset validation), **but cannot run VoxCPM2 inference (~8 GB VRAM) or LoRA fine-tuning (~16–20 GB VRAM)**.

**Cloud Compute Options Identified (No Paid Spend Initiated):**
1. **Google Colab Free Tier (`google-colab` MCP verified eligible):** Provides **NVIDIA T4 (16 GB VRAM)** at **$0**. Viable for P5 baseline inference (`~8 GB VRAM`), IndicF5 experiments, and experimental low-token VoxCPM2 LoRA tests (`batch_size=1`, `max_batch_tokens=2048–4096`).
2. **Lightning AI (`LIGHTNING_API_KEY` invalid/expired service key on check):** Key exists in environment, but `TeamspaceApi.list_teamspaces()` returned `invalid service account key` and no local `~/.lightning/credentials.json` is configured. Once re-authenticated by the user, Lightning AI offers **NVIDIA L4 (24 GB VRAM, ~$0.79/hr)** and **A10G (24 GB VRAM)** — ideal for full-comfort VoxCPM2 LoRA training (~20 GB VRAM). *No paid GPU usage will be started without explicit user approval.*

---

## 7. Primary Sources

1. OpenBMB VoxCPM Repository & README (VoxCPM2 release, benchmarks, licenses): https://github.com/OpenBMB/VoxCPM
2. VoxCPM Official Fine-Tuning Guide & Architecture Docs: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html and https://voxcpm.readthedocs.io/en/latest/models/architecture.html
3. VoxCPM2 Technical Report: https://arxiv.org/abs/2606.06928
4. FunAudioLLM CosyVoice Repository & README: https://github.com/FunAudioLLM/CosyVoice
5. SWivid F5-TTS Repository & License: https://github.com/SWivid/F5-TTS
6. AI4Bharat IndicF5 Model Card: https://huggingface.co/ai4bharat/IndicF5
7. Resemble AI Chatterbox Repository (Archived Notice & Specs): https://github.com/resemble-ai/chatterbox
8. MyShell OpenVoice Repository: https://github.com/myshell-ai/OpenVoice
