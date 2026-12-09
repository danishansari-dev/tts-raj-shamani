"""Unit tests for long-form chunking, crossfade stitching, and paragraph regeneration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.inference.longform_synthesizer import LongFormSynthesizer
from src.inference.text_chunker import chunk_script


class _MockTTSEngine:
    """Deterministic sine-burst TTS stub to verify long-form stitching without GPU weights."""

    def synthesize_chunk(self, text: str, seed: int = 42, **kwargs):
        sr = 24000
        dur = max(0.8, min(3.0, 0.04 * len(text)))
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        freq = 160.0 + (seed % 50)
        wav = 0.2 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        return wav, sr


def test_hinglish_script_chunking_respects_boundaries():
    script = (
        "Welcome back to Figuring Out. आज हम तीन important frameworks समझेंगे!\n\n"
        "First framework है consistency. Second framework है leverage, जो आपको long-term में scale देता है।"
    )
    chunks = chunk_script(script, target_chars=70, max_chars=120)
    assert len(chunks) >= 2
    assert chunks[0].paragraph_idx == 0
    assert chunks[-1].paragraph_idx == 1
    assert all(len(c.text) <= 120 for c in chunks)


def test_longform_generate_export_and_paragraph_regen(tmp_path: Path, monkeypatch):
    import src.inference.longform_synthesizer as lf_mod

    monkeypatch.setattr(lf_mod, "resolve_path", lambda p: tmp_path / p)
    synth = LongFormSynthesizer(engine=_MockTTSEngine())
    meta = synth.generate_script(
        script="Paragraph one sentence.\n\nParagraph two sentence.",
        sample_rate=24000,
        job_id="test_job",
    )
    assert Path(meta["wav_path"]).exists()
    assert Path(meta["mp3_path"]).exists()
    assert meta["duration_sec"] > 1.5

    regen = synth.regenerate_paragraph("test_job", paragraph_idx=1, new_text="Updated paragraph two.")
    assert regen["paragraphs"][1] == "Updated paragraph two."
    assert Path(regen["wav_path"]).exists()
