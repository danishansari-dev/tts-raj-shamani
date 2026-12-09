"""Unit tests for transcript language classification, confidence gating, and session splits."""

from __future__ import annotations

from src.dataset_validation.build_splits import split_by_source_session
from src.transcription.transcribe_segments import classify_transcript_language, evaluate_transcript_confidence


def test_classify_transcript_language_preserves_hinglish():
    assert classify_transcript_language("Today we will discuss revenue growth.", "en") == "English"
    assert classify_transcript_language("आज हम बिज़नेस के बारे में बात करेंगे।", "hi") == "Hindi"
    assert classify_transcript_language("आज हम startup ecosystem और revenue model समझेंगे।", "hi") == "Hinglish"


def test_confidence_gating_flags_low_confidence_and_hallucination():
    status_ok, _, flags_ok = evaluate_transcript_confidence(
        text="This is a clear and normal English sentence for training.",
        duration_sec=4.0,
        avg_logprob=-0.18,
        mean_word_prob=0.92,
        compression_ratio=1.2,
        no_speech_prob=0.05,
    )
    assert status_ok == "approved"
    assert flags_ok == []

    status_rev, _, flags_rev = evaluate_transcript_confidence(
        text="कुछ शब्द शायद धुंधले थे।",
        duration_sec=2.5,
        avg_logprob=-0.65,
        mean_word_prob=0.58,
        compression_ratio=1.3,
        no_speech_prob=0.10,
    )
    assert status_rev == "needs_review"
    assert any("low_avg_logprob" in f for f in flags_rev)

    status_rej, _, _ = evaluate_transcript_confidence(
        text="repeat repeat repeat",
        duration_sec=3.0,
        avg_logprob=-0.2,
        mean_word_prob=0.9,
        compression_ratio=3.1,
        no_speech_prob=0.05,
    )
    assert status_rej == "rejected"


def test_session_grouped_splits_have_no_leakage():
    rows = []
    for sid in ("SRC_A", "SRC_B", "SRC_C", "SRC_D", "SRC_E"):
        for k in range(4):
            rows.append(
                {
                    "audio_file": f"dataset/processed/{sid}/{sid}_seg{k:04d}.wav",
                    "transcript": "Sample text",
                    "language": "English",
                    "speaker": "Raj Shamani",
                    "duration": "6.0",
                    "quality": "high",
                }
            )
    tr, va, te = split_by_source_session(rows, val_ratio=0.2, test_ratio=0.2, seed=42)
    tr_s = {r["audio_file"].split("/")[-2] for r in tr}
    va_s = {r["audio_file"].split("/")[-2] for r in va}
    te_s = {r["audio_file"].split("/")[-2] for r in te}
    assert tr_s.isdisjoint(va_s)
    assert tr_s.isdisjoint(te_s)
    assert va_s.isdisjoint(te_s)
    assert len(tr) + len(va) + len(te) == len(rows)
