# Dataset Curation Pipeline

## 1. Source Acquisition & Audio Extraction
- **Sources:** 32 authorized recordings (`31` solo episodes via official RSS + `RSS_FO435`), tracked in `dataset/source_manifest.csv` (`32 processed, 0 failed`).
- **Standardization:** Extracted to 48 kHz mono PCM WAV with LUFS normalization.

---

## 2. Speaker Isolation & Verification
- **VAD & Segmentation:** Silero VAD segmented speech into natural 2–15s utterances.
- **Multi-Speaker Diarization:** Guest turns (e.g., `RSS_FO435`) and overlapping speech were rejected (`746` rejected segments logged in `dataset/rejected/rejection_log.csv`, `215` flagged in `dataset/review_queue.csv`).
- **Speaker Verification:** `speechbrain/spkrec-ecapa-voxceleb` embeddings isolated **921 verified Raj Shamani segments (`241.9 min`)**.

---

## 3. Transcription & Quality Filtering
- **ASR Model Selection:** Upgraded from `medium` (which exhibited script hallucinations at `-2.73` logprob) and `large-v3-turbo` (which silently translated Hindi to English) to **`faster-whisper large-v3`** (`beam_size=2`, `temperature=[0.0, 0.2]`).
- **Final Approved Corpus:** **`884` segments (`230.83 min` / `3.847 hours`)** (`9` held in `dataset/transcript_review_queue.csv`, `28` rejected):
  - **English:** 707 clips
  - **Hinglish:** 143 clips
  - **Hindi:** 32 clips
  - **Urdu-script:** 2 clips
  - **Acoustic Quality:** `48,000 Hz`, `100%` transcript completeness, `35.48 dB` mean SNR, `0.6869` mean ECAPA speaker similarity.

---

## 4. Zero-Leakage Splits & Validation
- `src/dataset_validation/build_splits.py` partitions clips at the **recording session level** into `train` (`671`), `validation` (`118`), and `test` (`95`), preventing speaker/room acoustic leakage across splits.
- Exported VoxCPM2 training manifests: `dataset/splits/voxcpm_train.jsonl`, `dataset/splits/voxcpm_val.jsonl`, and `dataset/splits/voxcpm_test.jsonl`.
- Statistical plots and detailed corpus analysis are documented in [`research/DATASET_REPORT.md`](../research/DATASET_REPORT.md) and `research/figures/01..05_*.png`.
