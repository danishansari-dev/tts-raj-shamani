"""Stdio MCP server wrapping ``lightning_sdk`` for Lightning AI training workflows.

Exposes tools for checking authentication status, managing Studios (list, status,
start, stop, run commands, upload/download files), and managing Jobs (list, run).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

# Send all logs to stderr because stdout is reserved for MCP JSON-RPC frames.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("lightning_mcp_server")

# Suppress tqdm progress bars globally so SDK transfers cannot corrupt stdio JSON-RPC.
os.environ.setdefault("TQDM_DISABLE", "1")

mcp = FastMCP(
    "lightning-ai",
    instructions=(
        "Manage Lightning AI Studios, file transfers, remote commands, and training Jobs "
        "via lightning_sdk."
    ),
)


def _format_status(value: Any) -> str:
    """Normalize SDK enum/status objects into a plain string for JSON serialization."""
    if value is None:
        return "unknown"
    return getattr(value, "value", str(value))


def _format_machine(value: Any) -> str | None:
    """Normalize SDK Machine enum or string into a readable machine name."""
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


@contextlib.contextmanager
def _redirect_sdk_stdout():
    """Redirect stdout to stderr while calling lightning_sdk.

    lightning_sdk occasionally writes status or progress text to stdout; in a stdio
    MCP server any non-JSON-RPC output on stdout breaks the protocol stream.
    """
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _import_sdk() -> Any:
    """Import lightning_sdk lazily so server startup stays fast and testable."""
    import lightning_sdk

    return lightning_sdk


def _build_auth_remediation(error_message: str | None = None) -> list[str]:
    """Return actionable steps to fix Lightning AI authentication issues."""
    steps = [
        (
            "If LIGHTNING_API_KEY is set to an invalid or expired service account key, "
            "unset LIGHTNING_API_KEY (and LIGHTNING_USER_ID) in your environment or replace "
            "it with a current key from Lightning AI -> Settings -> API Keys."
        ),
        (
            "For interactive user login, run `lightning login` (or "
            "`.venv\\Scripts\\lightning.exe login`) in a terminal to create "
            "~/.lightning/credentials.json."
        ),
    ]
    if error_message and "invalid service account key" in error_message.lower():
        steps.insert(
            0,
            "Detected invalid LIGHTNING_API_KEY: lightning_sdk refuses the env var key "
            "even if ~/.lightning/credentials.json exists, so unset LIGHTNING_API_KEY first.",
        )
    return steps


def _resolve_teamspaces(
    sdk: Any,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> list[Any]:
    """Resolve either the requested Teamspace or all Teamspaces for the active User."""
    if teamspace:
        return [sdk.Teamspace(name=teamspace, org=org, user=user)]
    user_obj = sdk.User(name=user) if user else sdk.User()
    teamspaces = list(getattr(user_obj, "teamspaces", []) or [])
    if not teamspaces:
        # Fallback to the default Teamspace when User.teamspaces is empty.
        return [sdk.Teamspace(org=org, user=user)]
    return teamspaces


def _serialize_studio(studio: Any, teamspace_name: str | None = None) -> dict[str, Any]:
    """Extract a JSON-safe summary dictionary from a Studio instance."""
    ts = getattr(studio, "teamspace", None)
    resolved_ts = teamspace_name or getattr(ts, "name", None)
    return {
        "name": getattr(studio, "name", None),
        "teamspace": resolved_ts,
        "status": _format_status(getattr(studio, "status", None)),
        "machine": _format_machine(getattr(studio, "machine", None)),
    }


def _serialize_job(job: Any, teamspace_name: str | None = None) -> dict[str, Any]:
    """Extract a JSON-safe summary dictionary from a Job instance."""
    ts = getattr(job, "teamspace", None)
    resolved_ts = teamspace_name or getattr(ts, "name", None)
    return {
        "name": getattr(job, "name", None),
        "teamspace": resolved_ts,
        "status": _format_status(getattr(job, "status", None)),
        "machine": _format_machine(getattr(job, "machine", None)),
    }


@mcp.tool()
def lightning_auth_status() -> dict[str, Any]:
    """Check Lightning AI authentication and environment configuration without exposing secrets.

    Inspects environment variables (``LIGHTNING_API_KEY``, ``LIGHTNING_USER_ID``),
    ``~/.lightning/credentials.json``, and attempts a non-interactive SDK user lookup
    when credentials are present. Returns remediation guidance if auth is missing or invalid.
    """
    api_key_set = bool(os.environ.get("LIGHTNING_API_KEY"))
    user_id_set = bool(os.environ.get("LIGHTNING_USER_ID"))
    credentials_path = Path.home() / ".lightning" / "credentials.json"
    credentials_file_exists = credentials_path.is_file()

    # Never invoke browser-based login from a headless stdio MCP server.
    if not api_key_set and not credentials_file_exists:
        return {
            "authenticated": False,
            "env": {
                "LIGHTNING_API_KEY_set": False,
                "LIGHTNING_USER_ID_set": user_id_set,
                "LIGHTNING_TEAMSPACE": os.environ.get("LIGHTNING_TEAMSPACE"),
                "LIGHTNING_ORG": os.environ.get("LIGHTNING_ORG"),
            },
            "credentials_file_exists": False,
            "credentials_path": str(credentials_path),
            "error": "No Lightning AI credentials found in environment or ~/.lightning/credentials.json.",
            "remediation": _build_auth_remediation(),
        }

    sdk = _import_sdk()
    authenticated = False
    username: str | None = None
    error_message: str | None = None

    try:
        with _redirect_sdk_stdout():
            user_obj = sdk.User()
            username = getattr(user_obj, "name", None)
            authenticated = True
    except Exception as exc:  # noqa: BLE001 - surface exact SDK auth failure safely
        error_message = str(exc)

    result: dict[str, Any] = {
        "authenticated": authenticated,
        "username": username,
        "env": {
            "LIGHTNING_API_KEY_set": api_key_set,
            "LIGHTNING_USER_ID_set": user_id_set,
            "LIGHTNING_TEAMSPACE": os.environ.get("LIGHTNING_TEAMSPACE"),
            "LIGHTNING_ORG": os.environ.get("LIGHTNING_ORG"),
        },
        "credentials_file_exists": credentials_file_exists,
        "credentials_path": str(credentials_path),
    }
    if error_message:
        result["error"] = error_message
        result["remediation"] = _build_auth_remediation(error_message)
    return result


@mcp.tool()
def list_studios(
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """List Lightning AI Studios in a specific teamspace or across all accessible teamspaces.

    Args:
        teamspace: Optional teamspace name. If omitted, lists Studios across all user teamspaces.
        org: Optional organization name.
        user: Optional owner username.
    """
    sdk = _import_sdk()
    studios_out: list[dict[str, Any]] = []
    with _redirect_sdk_stdout():
        for ts in _resolve_teamspaces(sdk, teamspace=teamspace, org=org, user=user):
            ts_name = getattr(ts, "name", teamspace)
            for studio in getattr(ts, "studios", []) or []:
                studios_out.append(_serialize_studio(studio, teamspace_name=ts_name))
    return {"count": len(studios_out), "studios": studios_out}


@mcp.tool()
def studio_status(
    name: str,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Get the current status and machine type of an existing Lightning AI Studio.

    Args:
        name: Studio name.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        # create_ok=False prevents accidentally provisioning a new Studio on a typo.
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=False,
        )
        return _serialize_studio(studio, teamspace_name=teamspace)


@mcp.tool()
def start_studio(
    name: str,
    machine: str | None = None,
    interruptible: bool | None = None,
    max_runtime: int | None = None,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
    create_ok: bool = False,
) -> dict[str, Any]:
    """Start a Lightning AI Studio on the specified machine type.

    Args:
        name: Studio name.
        machine: Optional machine name (e.g. ``CPU``, ``T4``, ``L4``, ``A100``).
        interruptible: Whether to request an interruptible/spot instance.
        max_runtime: Optional maximum runtime in seconds.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
        create_ok: Whether to create the Studio if it does not already exist.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=create_ok,
        )
        studio.start(
            machine=machine,
            interruptible=interruptible,
            max_runtime=max_runtime,
        )
        return _serialize_studio(studio, teamspace_name=teamspace)


@mcp.tool()
def stop_studio(
    name: str,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Stop a running Lightning AI Studio.

    Args:
        name: Studio name.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=False,
        )
        studio.stop()
        return _serialize_studio(studio, teamspace_name=teamspace)


@mcp.tool()
def run_studio_command(
    name: str,
    command: str,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Execute a shell or training command on a running Lightning AI Studio.

    Args:
        name: Studio name.
        command: Shell command to execute on the Studio.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=False,
        )
        # run_with_exit_code returns both stdout/stderr output and exit status.
        output, exit_code = studio.run_with_exit_code(command)
        return {
            "studio": getattr(studio, "name", name),
            "command": command,
            "exit_code": exit_code,
            "output": output,
        }


@mcp.tool()
def upload_to_studio(
    name: str,
    local_path: str,
    remote_path: str | None = None,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Upload a local file or directory to a Lightning AI Studio.

    Args:
        name: Studio name.
        local_path: Local file or directory path to upload.
        remote_path: Optional destination path on the Studio.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
    """
    if not os.path.exists(local_path):
        raise FileNotFoundError(f"Local path does not exist: {local_path}")

    sdk = _import_sdk()
    is_dir = os.path.isdir(local_path)
    with _redirect_sdk_stdout():
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=False,
        )
        if is_dir:
            studio.upload_folder(local_path, remote_path=remote_path, progress_bar=False)
        else:
            studio.upload_file(local_path, remote_path=remote_path, progress_bar=False)

    return {
        "studio": name,
        "kind": "folder" if is_dir else "file",
        "local_path": local_path,
        "remote_path": remote_path,
        "status": "uploaded",
    }


@mcp.tool()
def download_from_studio(
    name: str,
    remote_path: str,
    local_path: str | None = None,
    is_folder: bool = False,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Download a file or directory from a Lightning AI Studio to the local machine.

    Args:
        name: Studio name.
        remote_path: Source path on the Studio.
        local_path: Optional local destination path.
        is_folder: Set true when downloading a directory instead of a single file.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        studio = sdk.Studio(
            name=name,
            teamspace=teamspace,
            org=org,
            user=user,
            create_ok=False,
        )
        if is_folder:
            studio.download_folder(remote_path, target_path=local_path)
        else:
            studio.download_file(remote_path, file_path=local_path)

    return {
        "studio": name,
        "kind": "folder" if is_folder else "file",
        "remote_path": remote_path,
        "local_path": local_path,
        "status": "downloaded",
    }


@mcp.tool()
def list_jobs(
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """List Lightning AI Jobs in a specific teamspace or across all accessible teamspaces.

    Args:
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
        tags: Optional list of job tags to filter by.
    """
    sdk = _import_sdk()
    jobs_out: list[dict[str, Any]] = []
    with _redirect_sdk_stdout():
        for ts in _resolve_teamspaces(sdk, teamspace=teamspace, org=org, user=user):
            ts_name = getattr(ts, "name", teamspace)
            jobs = ts.list_jobs(tags=tags) if tags else ts.list_jobs()
            for job in jobs or ():
                jobs_out.append(_serialize_job(job, teamspace_name=ts_name))
    return {"count": len(jobs_out), "jobs": jobs_out}


@mcp.tool()
def run_job(
    name: str,
    machine: str = "L4",
    command: str | None = None,
    studio: str | None = None,
    image: str | None = None,
    teamspace: str | None = None,
    org: str | None = None,
    user: str | None = None,
    env: dict[str, str] | None = None,
    interruptible: bool = False,
    max_runtime: int | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Launch a Lightning AI Job on the specified machine.

    Args:
        name: Job name.
        machine: Machine type (e.g. ``L4``, ``A100``, ``H100``, ``CPU``). Defaults to ``L4``.
        command: Command to execute in the job.
        studio: Optional Studio name whose environment/snapshot to run from.
        image: Optional container image URI.
        teamspace: Optional teamspace name.
        org: Optional organization name.
        user: Optional owner username.
        env: Optional environment variables dictionary for the job.
        interruptible: Whether to use an interruptible/spot instance.
        max_runtime: Optional maximum runtime in seconds.
        tags: Optional list of tags to attach to the job.
    """
    sdk = _import_sdk()
    with _redirect_sdk_stdout():
        job = sdk.Job.run(
            name=name,
            machine=machine,
            command=command,
            studio=studio,
            image=image,
            teamspace=teamspace,
            org=org,
            user=user,
            env=env,
            interruptible=interruptible,
            max_runtime=max_runtime,
            tags=tags,
        )
        return _serialize_job(job, teamspace_name=teamspace)


def main() -> None:
    """Run the Lightning AI MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
