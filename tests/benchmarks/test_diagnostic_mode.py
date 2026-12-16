# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Diagnostic runs serve one AKLR-enabled server for a profiler to attach to, and are never published."""

from __future__ import annotations

from pathlib import Path

import pytest
from agentx import docker_launch, serving_config
from agentx import publish as agentx_publish
from agentx import runtime as agentx_runtime
from agentx import sweep as agentx_sweep
from e2e_perf import launcher
from e2e_perf import publish as e2e_publish
from e2e_perf import runtime as e2e_runtime
from e2e_perf import sweep as e2e_sweep
from utils import diagnostic
from utils.files import read_json, write_json


@pytest.mark.parametrize(
    ("framework", "name"), [("sglang", "SGLANG_TORCH_PROFILER_DIR"), ("vllm", "VLLM_TORCH_PROFILER_DIR")]
)
def test_profiler_env_names_the_framework_profiler_directory(tmp_path, framework, name):
    profile = tmp_path / "out" / "profile"
    assert diagnostic.profiler_env(framework, profile) == {name: str(profile)}
    assert profile.is_dir()


def test_profiler_env_rejects_an_unknown_framework(tmp_path):
    with pytest.raises(ValueError, match="atom"):
        diagnostic.profiler_env("atom", tmp_path / "profile")


def test_up_record_is_written_serving_and_then_ended(tmp_path):
    path = tmp_path / "up.json"
    record = diagnostic.write_up_record(
        path,
        url="http://127.0.0.1:30000",
        framework="sglang",
        model="served",
        point="tp8:4",
        logs=tmp_path,
        profile_dir=tmp_path / "profile",
        pid=123,
    )
    assert read_json(path) == record
    assert {key: record[key] for key in ("role", "status", "url", "logs", "profile_dir", "pid")} == {
        "role": "diagnostic",
        "status": "serving",
        "url": "http://127.0.0.1:30000",
        "logs": str(tmp_path),
        "profile_dir": str(tmp_path / "profile"),
        "pid": 123,
    }
    assert (record["framework"], record["model"], record["point"]) == ("sglang", "served", "tp8:4")
    assert record["updated_at"]
    ended = diagnostic.mark_up_ended(path, record)
    assert read_json(path) == ended
    assert ended["status"] == "ended"
    unchanged = ("role", "url", "framework", "model", "point", "logs", "profile_dir", "pid")
    assert {key: ended[key] for key in unchanged} == {key: record[key] for key in unchanged}
    assert not (tmp_path / "up.json.tmp").exists()


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ({"run": {"diagnostic": True}}, True),
        ({"run": {}, "control": {"run": {"diagnostic": True}}}, True),
        ({"run": {"diagnostic": "yes"}}, False),
        ({"run": {"completed": True}, "control": {"run": {}}}, False),
        ([], False),
    ],
)
def test_diagnostic_results_are_recognized(results, expected):
    assert diagnostic.is_diagnostic_results(results) is expected


def test_diagnostic_results_are_rejected_for_publication():
    diagnostic.reject_diagnostic_results({"run": {"completed": True}}, "results.json")
    with pytest.raises(ValueError, match="results.json: diagnostic results cannot be published"):
        diagnostic.reject_diagnostic_results({"run": {"diagnostic": True}}, "results.json")


class FakeServer:
    pid = 4321
    returncode = None

    def poll(self):
        return None


def up_record(out: Path) -> dict | None:
    return read_json(out / "up.json") if (out / "up.json").exists() else None


def agentx_point(framework: str = "sglang") -> dict:
    return {
        "arm": "tp8",
        "conc": 1,
        "gpus": 8,
        "exp_name": "fixture-tp8-c1",
        "served_model_name": "served-model",
        "client_env": {"FRAMEWORK": framework, "WEKA_LOADER_OVERRIDE": "loader"},
        "launch": {"command": ["serve", "--port"], "env": {"LAUNCH": "1"}},
        "runtime": {"port": None, "point_timeout_s": 60, "ready_timeout_s": 30, "poll_s": 1},
        "trace": {"repo": "example/trace", "revision": "f" * 40},
        "hashes": {"serve_spec_sha256": "e" * 64},
    }


def agentx_host(root: Path, diagnostic_run: bool) -> dict:
    return {
        "model_path": str(root / "model"),
        "tokenizer": "example/model",
        "inferencex_e2e": root / "inferencex",
        "agentx_runtime_dir": root / "agentx-runtime",
        "datasets_cache": root / "datasets",
        "trace_hub": root / "traces",
        "client_env_overrides": {},
        "server_image_env": {},
        **({"diagnostic": True} if diagnostic_run else {}),
    }


def mock_agentx_server(monkeypatch, out: Path) -> dict:
    seen = {"stopped": []}

    def popen(_command, env, **_kwargs):
        seen["env"] = env
        return FakeServer()

    def run_client(*_args, **_kwargs):
        seen["up_during_client"] = up_record(out)
        write_json(out / "fixture-tp8-c1.json", {"num_gpus": 8})
        return 0

    def stop(server):
        seen["stopped"].append(server.pid)

    monkeypatch.setattr(agentx_runtime, "wait_gpus_idle", lambda: 0)
    monkeypatch.setattr(agentx_runtime, "available_port", lambda: 30000)
    monkeypatch.setattr(agentx_runtime, "port_free", lambda _port: True)
    monkeypatch.setattr(agentx_runtime.subprocess, "Popen", popen)
    monkeypatch.setattr(agentx_runtime, "wait_ready", lambda *_args: None)
    monkeypatch.setattr(agentx_runtime, "run_client", run_client)
    monkeypatch.setattr(agentx_runtime, "stop", stop)
    return seen


@pytest.mark.parametrize(("framework", "name"), [("sglang", "SGLANG"), ("vllm", "VLLM")])
def test_agentx_diagnostic_server_gets_a_profiler_and_an_up_record(tmp_path, monkeypatch, framework, name):
    out = tmp_path / "point"
    out.mkdir()
    seen = mock_agentx_server(monkeypatch, out)
    aggregate = agentx_runtime.run_live(agentx_point(framework), out, agentx_host(tmp_path, True))
    assert aggregate == {"num_gpus": 8}
    assert seen["env"][f"{name}_TORCH_PROFILER_DIR"] == str(out / "profile")
    assert seen["env"]["LAUNCH"] == "1"
    up = seen["up_during_client"]
    assert (up["role"], up["status"], up["url"], up["pid"]) == (
        "diagnostic",
        "serving",
        "http://127.0.0.1:30000",
        FakeServer.pid,
    )
    assert (up["logs"], up["profile_dir"], up["framework"]) == (str(out), str(out / "profile"), framework)
    assert (up["model"], up["point"]) == ("served-model", "tp8:1")
    assert read_json(out / "up.json")["status"] == "ended"
    assert seen["stopped"] == [FakeServer.pid]


def test_agentx_measured_server_has_no_profiler_or_up_record(tmp_path, monkeypatch):
    out = tmp_path / "point"
    out.mkdir()
    seen = mock_agentx_server(monkeypatch, out)
    agentx_runtime.run_live(agentx_point(), out, agentx_host(tmp_path, False))
    assert not any(key.endswith("_TORCH_PROFILER_DIR") for key in seen["env"])
    assert not (out / "up.json").exists()
    assert not (out / "profile").exists()


def mock_agentx_main(tmp_path: Path, monkeypatch) -> tuple[Path, list[str], dict]:
    point = agentx_point()
    serving = {
        "schema": 4,
        "model": {"id": "fixture"},
        "target": {"id": "mi355x"},
        "framework": {"id": "sglang"},
        "image": {"run": "example.invalid/server@sha256:" + "a" * 64},
        "hardware": {"gpu_count": 8},
        "weights": {"repo": "example/model", "revision": "b" * 40},
        "source": {"kind": "inferencex", "repo": "example/source", "sha": "c" * 40},
        "client": {"repo": "example/source", "sha": "c" * 40},
        "grid_sha256": "d" * 64,
        "arms": {"tp8": {}},
        "points": [point],
    }
    serving["selection"] = serving_config.full_selection(serving)
    serving_path = tmp_path / "serving.json"
    write_json(serving_path, serving)
    modes: list[str] = []
    host: dict = {}

    def run_point(_point, out, point_host):
        modes.append(out.parent.parent.name)
        host.update(point_host)
        return {"arm": "tp8", "conc": 1, "status": "failed", "error": "mocked"}

    for name, value in {
        "selected_points": lambda _serving: [point],
        "aklr_sha": lambda: "a" * 40,
        "source_dirty": lambda: False,
        "validate_runtime": lambda _points: None,
        "execution_identity": lambda _serving: ({"server_environment": {"defaults_sha256": "0"}}, {}),
        "observed_hardware": lambda: {"devices": [{}] * 8},
        "validate_hardware": lambda *_args: None,
        "host_settings": lambda _args, _serving: {"client_env_overrides": {}},
        "check_draft_models": lambda *_args: None,
        "prepare_traces": lambda *_args: None,
        "client_packages": lambda _host: {},
        "server_packages": lambda _framework: {},
        "run_point": run_point,
    }.items():
        monkeypatch.setattr(agentx_runtime, name, value)
    return serving_path, modes, host


def test_agentx_diagnostic_run_measures_only_aklr_enabled(tmp_path, monkeypatch):
    serving, modes, host = mock_agentx_main(tmp_path, monkeypatch)
    out = tmp_path / "out"
    argv = ["--serving", str(serving), "--out", str(out), "--work", str(tmp_path / "work")]
    agentx_runtime.main([*argv, "--diagnostic"])
    results = read_json(out / "results.json")
    assert modes == ["enabled"]
    assert host["diagnostic"] is True
    assert results["run"]["diagnostic"] is True
    assert results["control"]["run"]["diagnostic"] is True
    assert results["control"]["points"] == []


def test_agentx_measured_run_keeps_both_modes_without_diagnostic_fields(tmp_path, monkeypatch):
    serving, modes, host = mock_agentx_main(tmp_path, monkeypatch)
    out = tmp_path / "out"
    agentx_runtime.main(["--serving", str(serving), "--out", str(out), "--work", str(tmp_path / "work")])
    results = read_json(out / "results.json")
    assert modes == ["disabled", "enabled"]
    assert "diagnostic" not in host
    assert "diagnostic" not in results["run"]
    assert "diagnostic" not in results["control"]["run"]


def forwarded(monkeypatch, runtime, launch) -> dict:
    seen = {}

    def run(argv_or_args, options=None):
        seen["options"] = argv_or_args if options is None else options
        return 1

    monkeypatch.setattr(runtime, "main", run)
    monkeypatch.setattr(launch, "run", run)
    return seen


@pytest.mark.parametrize("in_container", [True, False])
def test_agentx_sweep_forwards_diagnostic(tmp_path, monkeypatch, in_container):
    seen = forwarded(monkeypatch, agentx_runtime, docker_launch)
    monkeypatch.setattr(agentx_sweep, "summarize", lambda _out, code: code)
    argv = ["--serving", str(tmp_path / "serving.json"), "--out", str(tmp_path), "--diagnostic"]
    agentx_sweep.main([*argv, *(["--in-container"] if in_container else [])])
    assert "--diagnostic" in seen["options"]


def e2e_plan() -> dict:
    return {
        "model": {"id": "glm52-fp4"},
        "target": {"id": "mi355x"},
        "framework": {"id": "sglang"},
        "run_key": "k" * 64,
        "image": {"run": "example.invalid/sglang@sha256:" + "a" * 64},
        "hardware": {"gpu_count": 8},
        "weights": {"repo": "example/model", "revision": "b" * 40},
        "client": {"repo": "example/client", "sha": "c" * 40},
        "workloads": [],
        "recipe_sha256": "d" * 64,
        "recipe": {
            "gpus": 8,
            "served_model_name": "served-model",
            "launch": {"command": ["serve", "--port"], "env": {"LAUNCH": "1"}},
            "runtime": {"ready_timeout_s": 30, "poll_s": 1, "point_timeout_s": 60},
        },
    }


def mock_e2e_server(monkeypatch, out: Path) -> dict:
    seen = {}

    def start_server(_command, env, _log):
        seen["env"] = env
        return FakeServer()

    def stop(_server):
        seen["up_at_stop"] = up_record(out)

    monkeypatch.setattr(e2e_runtime, "wait_gpus_idle", lambda: 0)
    monkeypatch.setattr(e2e_runtime, "available_port", lambda: 31000)
    monkeypatch.setattr(e2e_runtime, "port_free", lambda _port: True)
    monkeypatch.setattr(e2e_runtime, "start_server", start_server)
    monkeypatch.setattr(e2e_runtime, "wait_ready", lambda *_args: None)
    monkeypatch.setattr(e2e_runtime, "stop", stop)
    return seen


@pytest.mark.parametrize("diagnostic_run", [True, False])
def test_e2e_diagnostic_server_gets_a_profiler_and_an_up_record(tmp_path, monkeypatch, diagnostic_run):
    out = tmp_path / "enabled"
    seen = mock_e2e_server(monkeypatch, out)
    host = {"model_path": str(tmp_path / "model"), "image_env": {}, "weights_mapped": []}
    if diagnostic_run:
        host["diagnostic"] = True
    e2e_runtime.run_mode(e2e_plan(), "enabled", host, out, {"points": []}, lambda: None)
    assert seen["env"]["LAUNCH"] == "1"
    if not diagnostic_run:
        assert "SGLANG_TORCH_PROFILER_DIR" not in seen["env"]
        assert seen["up_at_stop"] is None
        assert not (out / "profile").exists()
        return
    assert seen["env"]["SGLANG_TORCH_PROFILER_DIR"] == str(out / "profile")
    up = seen["up_at_stop"]
    assert (up["role"], up["status"], up["url"], up["pid"]) == (
        "diagnostic",
        "serving",
        "http://127.0.0.1:31000",
        FakeServer.pid,
    )
    assert (up["logs"], up["profile_dir"], up["model"]) == (str(out), str(out / "profile"), "served-model")
    assert up["point"] == "glm52-fp4/mi355x/sglang"
    assert read_json(out / "up.json")["status"] == "ended"


def mock_e2e_main(tmp_path: Path, monkeypatch) -> tuple[Path, list[tuple[str, bool | None]]]:
    plan = tmp_path / "plan.json"
    write_json(plan, e2e_plan())
    modes: list[tuple[str, bool | None]] = []

    def run_mode(_plan, mode, host, *_args):
        modes.append((mode, host.get("diagnostic")))

    for name, value in {
        "aklr_sha": lambda: "a" * 40,
        "source_dirty": lambda: False,
        "execution_identity": lambda _plan: ({}, {}),
        "observed_hardware": lambda: {"devices": []},
        "validate_hardware": lambda *_args: None,
        "snapshot": lambda *_args: tmp_path / "model",
        "fetch": lambda *_args: tmp_path / "inferencex",
        "server_packages": lambda _framework: {},
        "read_into_page_cache": lambda *_args, **_kwargs: (0, 0, []),
        "run_mode": run_mode,
    }.items():
        monkeypatch.setattr(e2e_runtime, name, value)
    return plan, modes


@pytest.mark.parametrize("diagnostic_run", [True, False])
def test_e2e_diagnostic_run_measures_only_aklr_enabled(tmp_path, monkeypatch, diagnostic_run):
    plan, modes = mock_e2e_main(tmp_path, monkeypatch)
    out = tmp_path / "out"
    argv = ["--plan", str(plan), "--out", str(out), "--work", str(tmp_path / "work"), "--hub", str(tmp_path)]
    e2e_runtime.main([*argv, *(["--diagnostic"] if diagnostic_run else [])])
    results = read_json(out / "results.json")
    if diagnostic_run:
        assert modes == [("enabled", True)]
        assert results["run"]["diagnostic"] is True
    else:
        assert modes == [("disabled", None), ("enabled", None)]
        assert "diagnostic" not in results["run"]


@pytest.mark.parametrize("in_container", [True, False])
def test_e2e_sweep_forwards_diagnostic(tmp_path, monkeypatch, in_container):
    seen = forwarded(monkeypatch, e2e_runtime, launcher)
    monkeypatch.setattr(e2e_sweep, "summarize", lambda _out, code: code)
    argv = ["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path), "--diagnostic"]
    e2e_sweep.main([*argv, *(["--in-container"] if in_container else [])])
    assert "--diagnostic" in seen["options"]


SOURCE = {"run_id": "1", "run_url": "url", "commit": "c" * 40, "ref": "main", "event": "schedule"}


def diagnostic_site(root: Path) -> Path:
    results = root / "models" / "fixture" / "results.json"
    write_json(results, {"run": {"diagnostic": True}, "control": {"run": {"diagnostic": True}}})
    write_json(root / "manifest.json", {"schema": 1, "run_id": "1", "targets": [], "groups": []})
    return results


@pytest.mark.parametrize("publish", [agentx_publish, e2e_publish])
def test_publish_refuses_diagnostic_results_before_touching_site_data(tmp_path, publish):
    results = diagnostic_site(tmp_path / "site")
    section = tmp_path / "site-data" / "section"
    with pytest.raises(ValueError, match=f"{results}: diagnostic results cannot be published"):
        publish.merge(tmp_path / "site", section, SOURCE)
    assert not section.exists()


@pytest.mark.parametrize("publish", [agentx_publish, e2e_publish])
def test_publish_command_fails_on_diagnostic_results(tmp_path, capsys, publish):
    diagnostic_site(tmp_path / "site")
    section = tmp_path / "section"
    argv = ["--site", str(tmp_path / "site"), "--section", str(section)]
    argv += [option for key, value in SOURCE.items() for option in (f"--{key.replace('_', '-')}", value)]
    assert publish.main(argv) == 1
    assert "diagnostic results cannot be published" in capsys.readouterr().err
    assert not section.exists()
