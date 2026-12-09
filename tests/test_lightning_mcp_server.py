"""Unit tests for the Lightning AI stdio MCP server."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.mcp import lightning_mcp_server as server


def _enum_val(val: str) -> SimpleNamespace:
    return SimpleNamespace(value=val)


def _machine_val(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def test_expected_tools_registered():
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {
        "lightning_auth_status",
        "list_studios",
        "studio_status",
        "start_studio",
        "stop_studio",
        "run_studio_command",
        "upload_to_studio",
        "download_from_studio",
        "list_jobs",
        "run_job",
    }.issubset(names)


def test_auth_status_missing_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("LIGHTNING_API_KEY", raising=False)
    monkeypatch.delenv("LIGHTNING_USER_ID", raising=False)
    monkeypatch.setattr(server.Path, "home", staticmethod(lambda: tmp_path))

    result = server.lightning_auth_status()
    assert result["authenticated"] is False
    assert result["credentials_file_exists"] is False
    assert any("lightning login" in step for step in result["remediation"])


def test_auth_status_invalid_api_key_never_leaks_secret(monkeypatch, tmp_path):
    secret = "super-secret-invalid-key-12345"
    monkeypatch.setenv("LIGHTNING_API_KEY", secret)
    monkeypatch.setenv("LIGHTNING_USER_ID", "user-123")
    monkeypatch.setattr(server.Path, "home", staticmethod(lambda: tmp_path))

    mock_sdk = MagicMock()
    mock_sdk.User.side_effect = RuntimeError(
        "Lightning refused the key in LIGHTNING_API_KEY: invalid service account key."
    )
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    result = server.lightning_auth_status()
    serialized = json.dumps(result)
    assert secret not in serialized
    assert result["authenticated"] is False
    assert result["env"]["LIGHTNING_API_KEY_set"] is True
    assert "invalid service account key" in result["error"]
    assert any("unset LIGHTNING_API_KEY" in step for step in result["remediation"])


def test_auth_status_valid(monkeypatch, tmp_path):
    secret = "valid-secret-key-999"
    monkeypatch.setenv("LIGHTNING_API_KEY", secret)
    monkeypatch.setattr(server.Path, "home", staticmethod(lambda: tmp_path))

    mock_sdk = MagicMock()
    mock_sdk.User.return_value = SimpleNamespace(name="raj-team")
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    result = server.lightning_auth_status()
    assert secret not in json.dumps(result)
    assert result["authenticated"] is True
    assert result["username"] == "raj-team"


def test_list_studios_across_user_teamspaces(monkeypatch):
    studio_a = SimpleNamespace(
        name="voxcpm-train",
        status=_enum_val("Running"),
        machine=_machine_val("L4"),
        teamspace=SimpleNamespace(name="default-ts"),
    )
    ts_a = SimpleNamespace(name="default-ts", studios=[studio_a])
    mock_sdk = MagicMock()
    mock_sdk.User.return_value = SimpleNamespace(teamspaces=[ts_a])
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    result = server.list_studios()
    assert result["count"] == 1
    assert result["studios"][0] == {
        "name": "voxcpm-train",
        "teamspace": "default-ts",
        "status": "Running",
        "machine": "L4",
    }


def test_studio_status_start_and_stop(monkeypatch):
    studio = MagicMock()
    studio.name = "voxcpm-train"
    studio.teamspace = SimpleNamespace(name="my-ts")
    studio.status = _enum_val("Stopped")
    studio.machine = _machine_val("CPU")

    def _start(machine=None, interruptible=None, max_runtime=None):
        studio.status = _enum_val("Running")
        studio.machine = _machine_val(machine or "CPU")

    def _stop():
        studio.status = _enum_val("Stopped")

    studio.start.side_effect = _start
    studio.stop.side_effect = _stop

    mock_sdk = MagicMock()
    mock_sdk.Studio.return_value = studio
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    status_res = server.studio_status(name="voxcpm-train", teamspace="my-ts")
    assert status_res["status"] == "Stopped"
    mock_sdk.Studio.assert_called_with(
        name="voxcpm-train",
        teamspace="my-ts",
        org=None,
        user=None,
        create_ok=False,
    )

    start_res = server.start_studio(
        name="voxcpm-train",
        machine="A100",
        interruptible=True,
        max_runtime=3600,
        teamspace="my-ts",
    )
    studio.start.assert_called_once_with(
        machine="A100",
        interruptible=True,
        max_runtime=3600,
    )
    assert start_res["status"] == "Running"
    assert start_res["machine"] == "A100"

    stop_res = server.stop_studio(name="voxcpm-train", teamspace="my-ts")
    studio.stop.assert_called_once()
    assert stop_res["status"] == "Stopped"


def test_run_studio_command(monkeypatch):
    studio = MagicMock()
    studio.name = "voxcpm-train"
    studio.run_with_exit_code.return_value = ("step=100 loss=0.42", 0)

    mock_sdk = MagicMock()
    mock_sdk.Studio.return_value = studio
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    res = server.run_studio_command(name="voxcpm-train", command="python train.py")
    studio.run_with_exit_code.assert_called_once_with("python train.py")
    assert res == {
        "studio": "voxcpm-train",
        "command": "python train.py",
        "exit_code": 0,
        "output": "step=100 loss=0.42",
    }


def test_upload_and_download_studio(monkeypatch, tmp_path):
    local_file = tmp_path / "config.yaml"
    local_file.write_text("max_steps: 1500\n", encoding="utf-8")
    local_dir = tmp_path / "dataset"
    local_dir.mkdir()

    studio = MagicMock()
    mock_sdk = MagicMock()
    mock_sdk.Studio.return_value = studio
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    res_file = server.upload_to_studio(
        name="voxcpm-train",
        local_path=str(local_file),
        remote_path="configs/config.yaml",
    )
    studio.upload_file.assert_called_once_with(
        str(local_file), remote_path="configs/config.yaml", progress_bar=False
    )
    assert res_file["kind"] == "file"

    res_dir = server.upload_to_studio(
        name="voxcpm-train",
        local_path=str(local_dir),
        remote_path="dataset",
    )
    studio.upload_folder.assert_called_once_with(
        str(local_dir), remote_path="dataset", progress_bar=False
    )
    assert res_dir["kind"] == "folder"

    with pytest.raises(FileNotFoundError):
        server.upload_to_studio(name="voxcpm-train", local_path=str(tmp_path / "missing.txt"))

    dl_file = server.download_from_studio(
        name="voxcpm-train",
        remote_path="checkpoints/last.ckpt",
        local_path="last.ckpt",
    )
    studio.download_file.assert_called_once_with("checkpoints/last.ckpt", file_path="last.ckpt")
    assert dl_file["kind"] == "file"

    dl_dir = server.download_from_studio(
        name="voxcpm-train",
        remote_path="checkpoints",
        local_path="./checkpoints",
        is_folder=True,
    )
    studio.download_folder.assert_called_once_with("checkpoints", target_path="./checkpoints")
    assert dl_dir["kind"] == "folder"


def test_list_jobs_and_run_job(monkeypatch):
    job = SimpleNamespace(
        name="voxcpm-finetune-1",
        status=_enum_val("Running"),
        machine=_machine_val("L4"),
        teamspace=SimpleNamespace(name="my-ts"),
    )
    ts = MagicMock()
    ts.name = "my-ts"
    ts.list_jobs.return_value = (job,)

    mock_sdk = MagicMock()
    mock_sdk.Teamspace.return_value = ts
    mock_sdk.Job.run.return_value = job
    monkeypatch.setattr(server, "_import_sdk", lambda: mock_sdk)

    listed = server.list_jobs(teamspace="my-ts", tags=["voxcpm"])
    ts.list_jobs.assert_called_once_with(tags=["voxcpm"])
    assert listed["count"] == 1
    assert listed["jobs"][0]["name"] == "voxcpm-finetune-1"

    launched = server.run_job(
        name="voxcpm-finetune-1",
        machine="A100",
        command="python src/training/run_voxcpm_train.py",
        studio="voxcpm-train",
        teamspace="my-ts",
        interruptible=True,
        tags=["voxcpm"],
    )
    mock_sdk.Job.run.assert_called_once_with(
        name="voxcpm-finetune-1",
        machine="A100",
        command="python src/training/run_voxcpm_train.py",
        studio="voxcpm-train",
        image=None,
        teamspace="my-ts",
        org=None,
        user=None,
        env=None,
        interruptible=True,
        max_runtime=None,
        tags=["voxcpm"],
    )
    assert launched["status"] == "Running"
