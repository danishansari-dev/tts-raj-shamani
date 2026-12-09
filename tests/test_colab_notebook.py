"""Validate structure and guardrails of the dedicated Colab training notebook."""

from __future__ import annotations

import json
from pathlib import Path


REQUIRED_SECTIONS = [
    "1. Environment Setup",
    "2. GPU Diagnostics",
    "3. Dependency Installation",
    "4. Google Drive Mounting",
    "5. Dataset Synchronization",
    "6. Audio Preprocessing",
    "7. Speaker Diarization",
    "8. Transcription",
    "9. Dataset Validation",
    "10. Pretrained VoxCPM2 Setup",
    "11. Baseline Inference",
    "12. LoRA Fine-Tuning",
    "13. Training Monitoring",
    "14. Checkpoint Verification",
    "15. Objective Model Evaluation",
    "16. Long-Form YouTube Narration Inference Test",
    "17. Export Trained Model",
]


def test_colab_training_notebook_structure_and_guardrails():
    nb_path = Path("notebooks/Google_Colab_TTS_Training.ipynb")
    assert nb_path.exists(), "Google_Colab_TTS_Training.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) >= 35

    all_markdown = "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown")
    for section in REQUIRED_SECTIONS:
        assert section in all_markdown, f"Missing notebook section: {section}"

    all_code = "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code")
    assert "torch.cuda.is_available()" in all_code
    assert "MyDrive/Raj_Shamani_TTS" in all_code
    assert "train_voxcpm_finetune.py" in all_code
