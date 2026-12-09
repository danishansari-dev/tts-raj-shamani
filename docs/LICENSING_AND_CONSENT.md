# Licensing, Rights, and Voice Consent

## 1. Speaker Voice Authorization
- **Target Speaker:** Raj Shamani
- **Authorization:** Written permission obtained from Raj Shamani and his team to collect authorized public recordings, construct a single-speaker training dataset, and fine-tune a dedicated neural TTS model for automated YouTube narration.
- **Dataset Governance:** All source URLs, rights verification flags, and acquisition statuses are tracked in `dataset/source_manifest.csv`. Multi-speaker guest turns and unverified segments are excluded prior to dataset split generation.

---

## 2. Model & Dependency Licensing
- **Backbone Model (`openbmb/VoxCPM2`):** Apache-2.0 License (permits commercial use, modification, and LoRA fine-tuning).
- **Audio & ML Tooling:**
  - `faster-whisper` (MIT), `silero-vad` (MIT), `pyannote.audio` (MIT), `speechbrain` (Apache-2.0), `jiwer` (Apache-2.0).
  - `FastAPI` (MIT), `React` / `Vite` / `Tailwind CSS` (MIT).

---

## 3. Responsible Use Guardrails
- Generated audio is intended solely for authorized content workflows approved by the voice rights holder.
- Do not redistribute raw speaker recordings or LoRA weights publicly without explicit consent from Raj Shamani and his team.
- Do not commit API keys, tokens, `.env` files, or private credentials to version control.
