# Model Evaluation Report

## 1. Evaluation Methodology

All objective speech evaluations are computed by `src/evaluation/evaluate_tts.py` against held-out Raj Shamani reference recordings (`dataset/splits/test.csv`):

- **ASR Intelligibility (`WER`, `CER`):** `faster-whisper` `large-v3` (`beam_size=2`, `temperature=0.0`) transcribes each synthesized WAV clip, and `jiwer` computes Word Error Rate and Character Error Rate against normalized reference text.
- **Speaker Similarity (`ECAPA-SIM`):** `speechbrain/spkrec-ecapa-voxceleb` extracts 192-D speaker embeddings for synthesized audio and compares cosine similarity against the mean speaker embedding of Raj Shamani's held-out test recordings.
- **Signal Quality & Prosody:** SNR (dB), clipping ratio, voiced ratio, and fundamental frequency (`F0` mean/std) are measured via `librosa`.
- **Latency (`RTF`):** Real-Time Factor = `generation_time_sec / audio_duration_sec` measured on NVIDIA Tesla T4 (15 GB VRAM).

---

## 2. Head-to-Head Comparison: Pretrained Baseline vs. LoRA Fine-Tuned (`step_0000150`)

| Metric (14 Fixed Prompts) | Exp 1: `VoxCPM2` Zero-Shot Baseline | Exp 2/3: `VoxCPM2` LoRA (`step_0000150`) | Delta |
|---|---:|---:|---:|
| **Mean Speaker Similarity (`ECAPA-SIM`)** | `0.5874` | **`0.7070`** | **`+0.1196` (+20.4%)** |
| **Mean WER** | **`0.0778`** (7.78%) | `0.1115` (11.15%) | `+0.0337` |
| **Mean CER** | **`0.0547`** (5.47%) | `0.0869` (8.69%) | `+0.0322` |
| **Mean Real-Time Factor (T4 GPU)** | **`2.0469x`** | `2.3614x` | `+0.3145x` |
| **Mean Signal-to-Noise Ratio** | **`32.44 dB`** | `26.84 dB` | `-5.60 dB` |
| **Peak Clipping Ratio** | `0.0000` | `0.0000` | `0.0000` |

### Key Findings
- **Speaker Identity Breakthrough:** 150 steps of LoRA fine-tuning raised mean ECAPA speaker similarity from `0.5874` to **`0.7070`** — exceeding Raj Shamani's natural dataset self-similarity baseline (`0.6869`), with large gains on conversational Hinglish and storytelling prompts (`question_02`: `0.6222 → 0.8089`, `question_01`: `0.5707 → 0.8019`, `en_long_01`: `0.6213 → 0.7744`, `story_01`: `0.5788 → 0.7485`, `youtube_longform_01`: `0.5656 → 0.7173`).
- **Prosody & Pitch Alignment:** Pitch variance increased across prompts (e.g., `pitch_std_hz` moving from ~10–19 Hz flat zero-shot delivery to ~24–40 Hz expressive conversational range), reflecting Raj Shamani's podcast cadence.
- **Intelligibility Trade-off:** English short/long/question prompts maintained `0.0000` WER/CER; the slight overall WER rise (`0.0778 → 0.1115`) comes primarily from ASR script/transliteration differences on `question_02` (`"artificial intelligence"` / `"workflow"` transcribed in Devanagari by Whisper) and `numbers_dates_01` (`"April 15"` vs `"15 April"`).

---

## 3. Experiment 1 — Pretrained `openbmb/VoxCPM2` Baseline (`experiments/baseline/baseline_eval_metrics.json`)

| Prompt ID | Category | Language | Duration (s) | Gen Time (s) | RTF | WER | CER | Speaker Sim | SNR (dB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_short_01` | `short_english` | English | 4.96 | 10.31 | 2.0780 | 0.0000 | 0.0000 | 0.5377 | 39.23 |
| `en_short_02` | `short_english` | English | 5.28 | 11.04 | 2.0902 | 0.0000 | 0.0000 | 0.5831 | 38.96 |
| `en_long_01` | `long_english` | English | 16.64 | 33.33 | 2.0031 | 0.0000 | 0.0000 | 0.6213 | 33.08 |
| `hi_01` | `hindi` | Hindi | 6.40 | 13.30 | 2.0780 | 0.1500 | 0.0426 | 0.5683 | 31.55 |
| `hi_02` | `hindi` | Hindi | 7.20 | 14.88 | 2.0660 | 0.0435 | 0.0091 | 0.5974 | 36.80 |
| `hinglish_01` | `hinglish` | Hinglish | 6.88 | 14.13 | 2.0544 | 0.1364 | 0.0496 | 0.6389 | 32.28 |
| `hinglish_02` | `hinglish` | Hinglish | 7.52 | 15.57 | 2.0699 | 0.2105 | 0.2500 | 0.5979 | 39.05 |
| `tech_01` | `technical_terminology` | English | 11.04 | 21.93 | 1.9864 | 0.1154 | 0.0856 | 0.5993 | 29.99 |
| `tech_02` | `technical_terminology` | Hinglish | 8.16 | 16.78 | 2.0566 | 0.0909 | 0.0429 | 0.5714 | 30.04 |
| `question_01` | `questions` | English | 7.36 | 14.88 | 2.0216 | 0.0000 | 0.0000 | 0.5707 | 43.47 |
| `question_02` | `questions` | Hinglish | 6.24 | 12.96 | 2.0763 | 0.0500 | 0.0545 | 0.6222 | 25.19 |
| `numbers_dates_01` | `numbers_and_dates` | English | 11.84 | 23.86 | 2.0148 | 0.1154 | 0.1791 | 0.5713 | 23.58 |
| `story_01` | `storytelling` | Hinglish | 10.72 | 22.10 | 2.0612 | 0.1136 | 0.0392 | 0.5788 | 21.95 |
| `youtube_longform_01` | `long_form_youtube` | Hinglish | 27.52 | 55.06 | 2.0007 | 0.0632 | 0.0134 | 0.5656 | 28.95 |

---

## 4. Experiment 3 — LoRA Fine-Tuned `VoxCPM2` (`experiments/lora/lora_eval_metrics.json`)

Evaluated on Kaggle GPU T4 x2 using checkpoint `step_0000150` (`checkpoints/voxcpm2_raj_shamani_lora/lora_weights.safetensors`).

| Prompt ID | Category | Language | Duration (s) | Gen Time (s) | RTF | WER | CER | Speaker Sim | SNR (dB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_short_01` | `short_english` | English | 5.44 | 19.70 | 3.6221 | 0.0000 | 0.0000 | 0.6490 | 24.26 |
| `en_short_02` | `short_english` | English | 7.68 | 17.07 | 2.2233 | 0.0000 | 0.0000 | 0.6198 | 26.65 |
| `en_long_01` | `long_english` | English | 19.68 | 44.61 | 2.2667 | 0.0000 | 0.0000 | 0.7744 | 31.50 |
| `hi_01` | `hindi` | Hindi | 7.52 | 17.25 | 2.2941 | 0.1500 | 0.0426 | 0.6033 | 25.54 |
| `hi_02` | `hindi` | Hindi | 8.96 | 20.50 | 2.2876 | 0.0435 | 0.0091 | 0.6753 | 30.91 |
| `hinglish_01` | `hinglish` | Hinglish | 8.64 | 19.57 | 2.2650 | 0.1364 | 0.0496 | 0.7456 | 24.14 |
| `hinglish_02` | `hinglish` | Hinglish | 9.60 | 21.81 | 2.2721 | 0.2105 | 0.2500 | 0.6775 | 24.57 |
| `tech_01` | `technical_terminology` | English | 12.32 | 27.83 | 2.2590 | 0.1538 | 0.1016 | 0.6701 | 25.37 |
| `tech_02` | `technical_terminology` | Hinglish | 11.20 | 25.19 | 2.2494 | 0.1364 | 0.0500 | 0.7347 | 29.67 |
| `question_01` | `questions` | English | 7.68 | 17.24 | 2.2449 | 0.0000 | 0.0000 | 0.8019 | 26.66 |
| `question_02` | `questions` | Hinglish | 8.32 | 19.06 | 2.2905 | 0.2500 | 0.4000 | 0.8089 | 25.40 |
| `numbers_dates_01` | `numbers_and_dates` | English | 15.36 | 34.59 | 2.2520 | 0.2692 | 0.2537 | 0.6721 | 24.59 |
| `story_01` | `storytelling` | Hinglish | 18.88 | 42.93 | 2.2739 | 0.1591 | 0.0490 | 0.7485 | 24.80 |
| `youtube_longform_01` | `long_form_youtube` | Hinglish | 33.12 | 74.80 | 2.2585 | 0.0526 | 0.0115 | 0.7173 | 31.70 |

---

## 5. Subjective MOS Evaluation Sheet

A paired blind-listening worksheet is provided at [`experiments/mos_listening_sheet.csv`](../experiments/mos_listening_sheet.csv) linking both `experiments/baseline/audio/*.wav` and `experiments/lora/audio/*.wav` across all 14 benchmark prompts (`naturalness`, `speaker_similarity`, `pronunciation`, `prosody`). Scores remain intentionally blank until human evaluators score the paired samples.
