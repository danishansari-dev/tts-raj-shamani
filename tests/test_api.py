"""FastAPI integration tests using a deterministic dummy speech engine (no GPU needed)."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.inference.longform_synthesizer import LongFormSynthesizer


class _DummyEngine:
    """Fast sine-wave synthesizer used to verify FastAPI job & audio export endpoints."""

    def synthesize_chunk(self, text: str, seed: int = 42, **_kwargs):
        sr = 48000
        dur = min(1.5, max(0.3, len(text) * 0.015))
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        wav = 0.25 * np.sin(2.0 * np.pi * (220.0 + (seed % 50)) * t)
        return wav.astype(np.float32), sr


def _wait_completed(client: TestClient, job_id: str, timeout_sec: float = 10.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s")


def test_api_health_experiments_and_synthesis_lifecycle():
    synth = LongFormSynthesizer(engine=_DummyEngine(), config_path="configs/inference_config.yaml")
    app = create_app(synthesizer=synth)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["model_id"] == "openbmb/VoxCPM2"

    exp = client.get("/experiments/summary")
    assert exp.status_code == 200
    assert "dataset" in exp.json()

    syn = client.post(
        "/synthesize",
        json={
            "text": "Welcome back to Figuring Out.\n\nआज हम focus और execution पर बात करेंगे।",
            "language": "Hinglish",
            "speed": 1.0,
            "sample_rate": 48000,
            "seed": 42,
        },
    )
    assert syn.status_code == 200
    jid = syn.json()["job_id"]

    done = _wait_completed(client, jid)
    assert done["status"] == "completed", done.get("error")
    assert len(done["paragraphs"]) == 2
    assert "wav" in done["outputs"] and "mp3" in done["outputs"]

    wav_dl = client.get(f"/jobs/{jid}/download/wav")
    assert wav_dl.status_code == 200
    assert wav_dl.headers["content-type"].startswith("audio/wav")

    mp3_dl = client.get(f"/jobs/{jid}/download/mp3")
    assert mp3_dl.status_code == 200
    assert mp3_dl.headers["content-type"].startswith("audio/mpeg")

    regen = client.post(
        f"/jobs/{jid}/regenerate-paragraph",
        json={"paragraph_idx": 1, "text": "आज हम consistency और clarity पर बात करेंगे।", "seed": 77},
    )
    assert regen.status_code == 200
    assert "consistency" in regen.json()["paragraphs"][1]

    hist = client.get("/history")
    assert hist.status_code == 200
    assert any(item["job_id"] == jid for item in hist.json()["jobs"])

    bad_fmt = client.get(f"/jobs/{jid}/download/ogg")
    assert bad_fmt.status_code == 400
    missing = client.get("/jobs/nonexistent_id")
    assert missing.status_code == 404
