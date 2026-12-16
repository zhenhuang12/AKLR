# SPDX-License-Identifier: MIT
"""Attach a profiler to a diagnostic benchmark server, describe it in up.json, and keep its results unpublished."""

from __future__ import annotations

from pathlib import Path

from utils.files import utc_now, write_json

PROFILER_DIR_ENV = {"sglang": "SGLANG_TORCH_PROFILER_DIR", "vllm": "VLLM_TORCH_PROFILER_DIR"}


def profiler_env(framework: str, profile_dir: Path) -> dict[str, str]:
    """The server environment that sends the framework's torch profiler traces to ``profile_dir``."""
    if framework not in PROFILER_DIR_ENV:
        raise ValueError(f"no torch profiler directory variable for framework {framework!r}")
    profile_dir.mkdir(parents=True, exist_ok=True)
    return {PROFILER_DIR_ENV[framework]: str(profile_dir)}


def write_up_record(
    path: Path,
    *,
    url: str,
    framework: str,
    model: str,
    point: str,
    logs: Path,
    profile_dir: Path,
    pid: int,
    status: str = "serving",
    role: str = "diagnostic",
) -> dict:
    """Write the up.json that analyze-workload-profile's --up reads to find the serving process."""
    record = {
        "role": role,
        "status": status,
        "url": url,
        "framework": framework,
        "model": model,
        "point": point,
        "logs": str(logs),
        "profile_dir": str(profile_dir),
        "pid": pid,
        "updated_at": utc_now(),
    }
    write_json(path, record)
    return record


def mark_up_ended(path: Path, record: dict) -> dict:
    """Record that the server described by ``record`` has stopped serving."""
    ended = {**record, "status": "ended", "updated_at": utc_now()}
    write_json(path, ended)
    return ended


def is_diagnostic_results(results: dict) -> bool:
    """Whether results come from a diagnostic run, whose measurements are not an E2E result."""
    if not isinstance(results, dict):
        return False
    control = results.get("control")
    runs = [results.get("run"), control.get("run") if isinstance(control, dict) else None]
    return any(isinstance(run, dict) and run.get("diagnostic") is True for run in runs)


def reject_diagnostic_results(results: dict, source: str | Path) -> None:
    if is_diagnostic_results(results):
        raise ValueError(f"{source}: diagnostic results cannot be published as measured E2E performance")
