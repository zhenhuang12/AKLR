# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The dependency check that runs before a server is started (benchmarks/workload/preflight.py), on a made-up AITER
source and a made-up AKLR tree. Nothing is fetched, imported from those trees, or run on a GPU."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import textwrap

import pytest
from workload import preflight

pytest.importorskip("packaging")

COMMIT = "a" * 40
DIGEST = "sha256:" + "b" * 64
IMAGE = f"vendor/engine:v1.0.0@{DIGEST}"
PACKAGES = {"amd-aiter": "0.1.30", "flydsl": "0.5.3", "triton": "3.8.0", "torch": "2.11.0", "sglang": "1.0.0"}
ROUTE = "sglang.layers.norm.apply"


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    return path


def aiter_source(root):
    put(root, "aiter/__init__.py", "")
    put(
        root,
        "aiter/plugin/__init__.py",
        """
        import os

        ENTRY_POINT_GROUP = "aiter.plugins"


        def route(*, op, version=1, supersedes=None):
            return lambda function: function


        def configure(providers=None):
            return os.getenv("AITER_PLUGINS", "1")
        """,
    )
    put(root, "aiter/ops/__init__.py", "")
    put(
        root,
        "aiter/ops/gemm.py",
        """
        from aiter.plugin import route

        raise RuntimeError("the check reads this file and never imports it")


        @route(op="gemm", version=1)
        def gemm(a, b):
            return a
        """,
    )


def aklr_tree(root):
    put(
        root,
        "pyproject.toml",
        """
        [project.entry-points."aiter.plugins"]
        aklr = "aklr.plugins.aiter.provider"
        """,
    )
    put(root, "aklr/plugins/aiter/provider/__init__.py", "")
    put(
        root,
        "aklr/plugins/aiter/provider/gemm/selector.py",
        """
        @selector("gemm", version=1)
        def select(args, kwargs):
            a, b = args
            return offer(args, run)


        def run(a, b):
            return a
        """,
    )
    schema = {"contract_id": "gemm@1.0", "kernel": {"requires": {"flydsl": ">=0.5"}}}
    put(root, "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm/0.json", json.dumps(schema))
    put(root, "aklr/plugins/sglang/__init__.py", f'sglang_route("{ROUTE}", versions="1.0.0")\n')
    put(root, "aklr/core/platform/env.py", 'AKLR_AITER_PLUGIN: str = "0"\nAKLR_SGLANG_PLUGIN: str = "0"\n')


def git(root, *args):
    quiet = (
        "-c",
        "user.name=Example",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "protocol.file.allow=always",
    )
    done = subprocess.run(["git", *quiet, "-C", str(root), *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def committed(root):
    """`root` as a checkout that holds exactly what is in it now; its HEAD."""
    if not (root / ".git").exists():
        git(root, "init", "-q")
    git(root, "add", "-A")
    if git(root, "status", "--porcelain"):
        git(root, "commit", "-qm", "state")
    return git(root, "rev-parse", "HEAD")


def recipe(*more, **changed):
    """A serving recipe: `more` is added to its command, the keyword arguments replace fields."""
    command = ["sglang", "serve", "--model-path", "${E2E_MODEL_PATH}", "--tp-size", "1", *more]
    return {"gpus": 1, "launch": {"command": command, "env": {"SGLANG_OPT": "1"}}, "aiter": "image"} | changed


@pytest.fixture
def request_of(tmp_path):
    """A request that passes, with fields replaced by the keyword arguments."""
    aiter_source(tmp_path / "aiter")
    aklr_tree(tmp_path / "aklr")
    put(tmp_path, "recipe.json", json.dumps(recipe()))
    put(tmp_path, "stack.json", json.dumps({"aiter": COMMIT, "sglang_image": IMAGE}))
    held = {
        "framework": {"name": "sglang", "version": "1.0.0"},
        "packages": PACKAGES,
        "aiter_commit": COMMIT,
        "prebuilt_modules": ["module_aiter_core"],
    }
    inventory = {"schema": "dependency-inventory/1", "images": {DIGEST: held}, "aiter": {}}
    put(tmp_path, "images.json", json.dumps(inventory))
    named = {"aiter": COMMIT}

    def build(**changed):
        # the trees as they are now are what the request names: a test changes them first and asks after
        aiter, aklr = committed(tmp_path / "aiter"), committed(tmp_path / "aklr")
        for file in (tmp_path / "stack.json", tmp_path / "images.json"):
            file.write_text(file.read_text().replace(named["aiter"], aiter))
        named["aiter"] = aiter
        return {
            "schema": "dependency-preflight-request/1",
            "purpose": "takeover",
            "framework": {"name": "sglang", "version": "1.0.0"},
            "image": IMAGE,
            "recipe": str(tmp_path / "recipe.json"),
            "stack": str(tmp_path / "stack.json"),
            "inventory": str(tmp_path / "images.json"),
            "aklr": str(tmp_path / "aklr"),
            "aklr_commit": aklr,
            "aiter": "image",
            "sources": {"aiter": str(tmp_path / "aiter"), "aiter_image": str(tmp_path / "aiter")},
            "env": {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"},
        } | changed

    return build


def command(tmp_path, request, *more):
    (tmp_path / "request.json").write_text(json.dumps(request))
    return preflight.main([*more, "--request", str(tmp_path / "request.json")])


def statuses(doc):
    return {path["id"]: path["status"] for path in doc["paths"]}


def test_a_stack_that_serves_every_path_passes_and_verifies(tmp_path, request_of, capsys):
    out = tmp_path / "preflight.json"
    assert command(tmp_path, request_of(), "check", "--out", str(out)) == 0
    doc = json.loads(out.read_text())
    assert doc["verdict"] == "pass", doc["why"]
    assert statuses(doc) == {"provider:aiter:gemm": "ready", "routes:sglang": "ready"}
    assert set(doc["verified"]) == {"image", "aiter", "plugin", "server_params"}
    assert all(item["ok"] for item in doc["verified"].values()), doc["verified"]
    assert command(tmp_path, request_of(), "verify", "--preflight", str(out)) == 0
    assert "dependency check: pass" in capsys.readouterr().out


def test_an_edited_document_or_a_changed_input_does_not_verify(tmp_path, request_of, capsys):
    out = tmp_path / "preflight.json"
    assert command(tmp_path, request_of(), "check", "--out", str(out)) == 0
    doc = json.loads(out.read_text())
    out.write_text(json.dumps(doc | {"inputs": doc["inputs"] | {"image": "another"}}))
    assert command(tmp_path, request_of(), "verify", "--preflight", str(out)) == 3
    out.write_text(json.dumps(doc))
    (tmp_path / "recipe.json").write_text(json.dumps(recipe("--another-flag")))
    assert command(tmp_path, request_of(), "verify", "--preflight", str(out)) == 3
    assert "run the check again" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changed, check",
    [
        ({"image": "vendor/engine:v1.0.0"}, "image_digest"),
        ({"image": "vendor/engine:v1.0.0@sha256:" + "d" * 64}, "inventory"),
        ({"aiter": "stack"}, "recipe_stack"),
        ({"framework": {"name": "sglang", "version": "2.0.0"}}, "inventory"),
    ],
    ids=["no digest", "an image nothing is recorded about", "not the recipe's AITER", "another version"],
)
def test_an_input_that_is_not_what_is_recorded_blocks(request_of, changed, check):
    doc = preflight.evaluate(request_of(**changed))
    assert doc["verdict"] == "blocked"
    assert check in [row["id"] for row in doc["checks"] if not row["ok"]], doc["why"]


def test_a_switch_the_run_forgot_blocks_and_says_which(request_of):
    doc = preflight.evaluate(request_of(env={"AKLR_SGLANG_PLUGIN": "1"}, aiter_stack="image"))
    assert doc["verdict"] == "blocked" and "AKLR_AITER_PLUGIN=1" in doc["why"], doc["why"]
    assert [fix["code"] for fix in doc["fixes"]] == ["set_env"]


def test_a_contract_turned_off_on_purpose_leaves_its_path_out_of_a_run_that_keeps_its_stack(request_of):
    env = {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1", "AKLR_DISABLE": "gemm@1.0"}
    doc = preflight.evaluate(request_of(env=env, aiter_stack="image"))
    assert doc["verdict"] == "partial", doc["why"]
    assert statuses(doc) == {"provider:aiter:gemm": "blocked", "routes:sglang": "ready"}
    assert all(item["ok"] for item in doc["verified"].values()), doc["verified"]


def test_a_function_of_the_library_is_judged_by_its_source(request_of):
    doc = preflight.evaluate(request_of(paths=[{"function": "aiter.ops.gemm.gemm"}]))
    assert statuses(doc) == {"function:aiter.ops.gemm.gemm": "ready"}, doc["why"]


def test_a_capture_needs_aklr_on_and_no_path_ready(tmp_path, request_of):
    (tmp_path / "aklr/aklr/plugins/sglang/__init__.py").write_text("")
    (tmp_path / "aklr/aklr/plugins/aiter/provider/gemm/selector.py").write_text("")
    doc = preflight.evaluate(request_of(purpose="capture"))
    assert doc["verdict"] == "partial" and "ready" not in statuses(doc).values(), doc["why"]
    off = preflight.evaluate(request_of(purpose="capture", env={"AKLR_AITER_PLUGIN": "1"}))
    assert off["verdict"] == "blocked" and "AKLR_SGLANG_PLUGIN=1 is not set" in off["why"]


def test_a_jit_directory_nothing_here_can_judge_blocks(tmp_path, request_of, monkeypatch):
    monkeypatch.setattr(preflight, "jit_cache", None)
    (tmp_path / "kept").mkdir()
    doc = preflight.evaluate(request_of(jit={"dir": str(tmp_path / "kept")}))
    assert doc["verdict"] == "blocked" and "leave the directory out" in doc["why"], doc["why"]


def test_what_cannot_be_read_is_not_a_pass(tmp_path, request_of, capsys):
    out = tmp_path / "preflight.json"
    out.write_text("an earlier pass")
    assert (
        command(tmp_path, request_of(recipe=str(tmp_path / "absent.json")), "check", "--out", str(out)) == 2
    )
    assert not out.exists()
    assert command(tmp_path, request_of(purpose="anything"), "check", "--out", str(out)) == 3
    assert "did not run" in capsys.readouterr().err


@pytest.mark.parametrize("planted", ["writable by others", "a link"])
def test_a_source_cache_another_user_could_have_made_is_not_used(tmp_path, monkeypatch, planted):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    base = tmp_path / "cache" / f"preflight-aiter-{preflight.os.getuid()}"
    base.parent.mkdir()
    if planted == "a link":
        (tmp_path / "elsewhere").mkdir()
        base.symlink_to(tmp_path / "elsewhere")
    else:
        base.mkdir()
        base.chmod(0o777)
    with pytest.raises(preflight.PreflightError, match="only this user can write"):
        preflight.fetched(COMMIT)


def test_reading_a_repository_runs_nothing_its_configuration_names(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path / "tree")], check=True)
    marker = tmp_path / "ran"
    hook = put(tmp_path, "hook.sh", f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    subprocess.run(["git", "-C", str(tmp_path / "tree"), "config", "core.fsmonitor", str(hook)], check=True)
    assert preflight.git(tmp_path / "tree", "status", "--porcelain") == ""
    assert not marker.exists()


NEWER = "e" * 40
ATTACH = "aiter/ops/gemm.py:10 gemm"
NO_ROUTE = "def gemm(a, b):\n    return a\n"


def attach_only(request_of, changed):
    """The fixes of a request that asks only where a new interface can attach (its one path is ready)."""
    doc = preflight.evaluate(request_of(paths=[{"routes": "sglang"}], used=[{"attach": [ATTACH]}], **changed))
    (point,) = doc["attach"][0]["points"]
    return point, [fix["code"] for fix in doc["fixes"]]


def beside_the_pinned_aiter(tmp_path, state):
    """The image's AITER has no plugin interface, and stack.json's, a later commit given beside it, is as `state`
    says. The changes to the request, and stack.json's commit."""
    image, later = tmp_path / "aiter", tmp_path / "later"
    (image / "aiter/plugin/__init__.py").unlink()
    put(image, "aiter/ops/gemm.py", NO_ROUTE)
    stack = json.loads((tmp_path / "stack.json").read_text())
    if state == "wrong directory":
        put(later, "other/__init__.py", "")
    elif state != "no source":
        aiter_source(later)
    if state == "another version":
        source = (later / "aiter/ops/gemm.py").read_text()
        (later / "aiter/ops/gemm.py").write_text(source.replace("version=1", "version=2"))
    if state in ("no route", "no plugin", "partly parsed"):
        put(later, "aiter/ops/gemm.py", NO_ROUTE)
    if state == "no plugin":
        (later / "aiter/plugin/__init__.py").unlink()
    if state == "partly parsed":
        put(later, "aiter/ops/later.py", "def broken(:\n")
    newer = committed(later) if later.exists() else NEWER
    put(tmp_path, "stack.json", json.dumps(stack | {"aiter": newer}))
    inventory = json.loads((tmp_path / "images.json").read_text())
    if state != "flydsl not recorded":
        inventory["aiter"][newer] = {"amd-aiter": "0.2.0", "flydsl": "0.5.3"}
    put(tmp_path, "images.json", json.dumps(inventory))
    return {"sources": {"aiter": str(later), "aiter_image": str(image)}}, newer


# A new interface's attach point asks only whether the op is routed: the selector for it is what is to be written.
@pytest.mark.parametrize(
    "state, op, function, attach",
    [
        ("usable", "use_stack_aiter", "use_stack_aiter", "use_stack_aiter"),
        ("no source", "read_source", "read_source", "read_source"),
        ("wrong directory", "read_source", "read_source", "read_source"),
        ("partly parsed", "read_source", "read_source", "read_source"),
        ("another version", "aklr_adapter", "aklr_adapter", "use_stack_aiter"),
        ("flydsl not recorded", "confirm_versions", "confirm_versions", "use_stack_aiter"),
        ("no route", "upstream", "upstream", "upstream"),
        ("no plugin", "upstream", "upstream", "upstream"),
    ],
)
def test_upstream_is_said_only_when_every_aiter_was_read_and_has_no_route(
    request_of, tmp_path, state, op, function, attach
):
    changed, newer = beside_the_pinned_aiter(tmp_path, state)
    paths = [{"op": "gemm"}, {"function": "aiter.ops.gemm.gemm"}]
    doc = preflight.evaluate(request_of(paths=paths, **changed))
    assert doc["verdict"] == "blocked"
    by_id = {path["id"]: path for path in doc["paths"]}
    for identifier, code in (("provider:aiter:gemm", op), ("function:aiter.ops.gemm.gemm", function)):
        path = by_id[identifier]
        assert path["status"] != "ready" and path["fix"]["code"] == code, path
        assert newer[:12] in path["why"], path["why"]
    point, codes = attach_only(request_of, changed)
    assert point["status"] == "blocked" and codes == [attach], (point, codes)
    # moving to the other AITER gives a point to attach to, which is not the same as being able to serve on it
    still_open = {
        "another version": "after switching, AKLR's selector still has to be checked",
        "flydsl not recorded": "after switching, the dependency versions still have to be confirmed",
    }
    assert (
        (still_open[state] in point["why"]) if state in still_open else ("still has" not in point["why"])
    ), point
    if "upstream" not in (op, function):
        assert "upstream" not in [fix["code"] for fix in doc["fixes"]]
    if state == "another version":
        assert "AKLR declares 1, the op is 2" in by_id["provider:aiter:gemm"]["why"]


@pytest.mark.parametrize(
    "state, code", [("usable", "read_source"), ("no route", "read_source"), ("no source", "read_source")]
)
def test_an_unread_serving_aiter_is_read_before_anything_is_concluded(request_of, tmp_path, state, code):
    changed, _ = beside_the_pinned_aiter(tmp_path, state)
    changed["sources"]["aiter_image"] = str(tmp_path / "absent")
    doc = preflight.evaluate(request_of(paths=[{"op": "gemm"}], **changed))
    assert doc["paths"][0]["fix"]["code"] == code
    point, codes = attach_only(request_of, changed)
    assert point["status"] == "blocked" and codes == [code], (point, codes)
    assert "upstream" not in [fix["code"] for fix in doc["fixes"]]


def test_a_hotspot_with_no_point_at_all_says_nothing_about_a_dependency(request_of):
    doc = preflight.evaluate(request_of(used=[{"attach": ["not a frame"]}]))
    codes = [fix["code"] for fix in doc["fixes"]]
    assert doc["verdict"] == "blocked" and "name_used" in codes and "upstream" not in codes, codes


def not_verified(doc):
    return [item for item, said in doc["verified"].items() if not said["ok"]]


@pytest.mark.parametrize(
    "changed, item",
    [
        ({"image": "vendor/engine:v1.0.0"}, "image"),
        ({"aiter_stack": "stack"}, "aiter"),
        ({"env": {"AKLR_SGLANG_PLUGIN": "1"}, "used": [{"routes": "sglang"}]}, "plugin"),
        ({"env": {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1", "SGLANG_OPT": "0"}}, "server_params"),
        ({"gpus": 2}, "server_params"),
    ],
    ids=[
        "image",
        "AITER",
        "a plugin some other path needs",
        "an environment the recipe does not have",
        "GPUs",
    ],
)
def test_one_of_the_four_not_verified_blocks_even_with_paths_ready(request_of, changed, item):
    doc = preflight.evaluate(request_of(**changed))
    assert doc["verdict"] == "blocked" and not_verified(doc) == [item], (doc["why"], doc["verified"])


@pytest.mark.parametrize(
    "written",
    [{"aiter": "image"}, recipe(gpus=2), recipe(launch={"command": ["vllm", "serve"], "env": {}})],
    ids=["no launch command", "a GPU count its command does not ask for", "another framework's command"],
)
def test_a_recipe_that_would_not_start_this_server_blocks(tmp_path, request_of, written):
    (tmp_path / "recipe.json").write_text(json.dumps(written))
    doc = preflight.evaluate(request_of())
    assert doc["verdict"] == "blocked" and not_verified(doc) == ["server_params"], doc["why"]


def test_a_switch_the_recipe_itself_turns_off_is_seen(tmp_path, request_of):
    written = recipe(launch={"command": recipe()["launch"]["command"], "env": {"AITER_PLUGINS": "0"}})
    (tmp_path / "recipe.json").write_text(json.dumps(written))
    doc = preflight.evaluate(request_of())
    assert doc["verdict"] == "blocked" and "plugin" in not_verified(doc), doc["why"]
    assert "unset AITER_PLUGINS" in doc["why"]


def test_a_capture_whose_aiter_cannot_be_read_stops(tmp_path, request_of):
    sources = {"aiter": str(tmp_path / "aiter"), "aiter_image": str(tmp_path / "absent")}
    doc = preflight.evaluate(request_of(purpose="capture", sources=sources))
    assert doc["verdict"] == "blocked" and not_verified(doc) == ["aiter"], doc["why"]


def safetensors(path, size=4, keep=None):
    """A well-formed safetensors file of one tensor of `size` bytes, cut to `keep` bytes when given."""
    header = json.dumps({"w": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((len(header).to_bytes(8, "little") + header + bytes(size))[:keep])


def shards(snapshot, names=("a", "b"), total=None, **damaged):
    """An index of one shard per name; `damaged` replaces how a shard is written."""
    files = {name: f"model-{at:05d}-of-{len(names):05d}.safetensors" for at, name in enumerate(names, 1)}
    (snapshot / "model.safetensors").unlink()
    index = {"weight_map": files} | ({"metadata": {"total_size": total}} if total is not None else {})
    put(snapshot, "model.safetensors.index.json", json.dumps(index))
    for name, file in files.items():
        damaged.get(name, safetensors)(snapshot / file)


CARD = "---\nlicense: apache-2.0\n---\n"


def cached(tmp_path, repo="org/model", revision="1" * 40, card=CARD):
    """A complete snapshot in a made-up hub cache."""
    root = tmp_path / "hub" / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / revision
    put(snapshot, "config.json", "{}")
    safetensors(snapshot / "model.safetensors")
    if card is not None:
        put(snapshot, "README.md", card)
    put(root, "refs/main", revision)
    return snapshot


def with_weights(tmp_path, request_of, weights=None, **changed):
    weights = {"repo": "org/model"} if weights is None else weights
    return preflight.evaluate(request_of(weights=weights, hub=str(tmp_path / "hub"), **changed))


def test_weights_in_the_cache_are_named_by_the_revision_the_server_takes(tmp_path, request_of):
    cached(tmp_path, card="---\nlicense: apache-2.0\n---\n")
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "pass" and doc["weights"]["status"] == "present", doc["why"]
    (found,) = doc["weights"]["repos"]
    assert found["resolved"] == "1" * 40 and found["license"] == "apache-2.0"
    assert "no pinned revision" in found["why"]
    pinned = with_weights(tmp_path, request_of, {"repo": "org/model", "revision": "1" * 40})
    assert "no pinned revision" not in pinned["weights"]["repos"][0]["why"]


def dead_link(path):
    path.symlink_to(path.parent / "not-downloaded")


def empty(path):
    path.write_bytes(b"")


def cut_short(path):
    safetensors(path, keep=-2)


def empty_bin(snapshot):
    (snapshot / "model.safetensors").unlink()
    empty(snapshot / "pytorch_model.bin")


def empty_index(snapshot):
    (snapshot / "model.safetensors").unlink()
    put(snapshot, "model.safetensors.index.json", json.dumps({"weight_map": {}}))


def second_of_two_absent(snapshot):
    (snapshot / "model.safetensors").rename(snapshot / "model-00001-of-00002.safetensors")


def unfinished_blob(snapshot):
    put(snapshot.parent.parent, "blobs/0f.incomplete", "")


@pytest.mark.parametrize(
    "weights, damage",
    [
        ({"repo": "org/absent"}, None),
        ({"repo": "org/model", "revision": "2" * 40}, None),
        ({"repo": "org/model"}, lambda snapshot: shards(snapshot, b=dead_link)),
        ({"repo": "org/model"}, lambda snapshot: shards(snapshot, b=empty)),
        ({"repo": "org/model"}, lambda snapshot: shards(snapshot, b=cut_short)),
        ({"repo": "org/model"}, lambda snapshot: shards(snapshot, total=9)),
        ({"repo": "org/model"}, empty_index),
        ({"repo": "org/model"}, lambda snapshot: empty(snapshot / "model.safetensors")),
        # a format with no header to read: only its size says it is not there
        ({"repo": "org/model"}, empty_bin),
        ({"repo": "org/model"}, lambda snapshot: cut_short(snapshot / "model.safetensors")),
        ({"repo": "org/model"}, lambda snapshot: (snapshot / "model.safetensors").write_text("not a header")),
        ({"repo": "org/model"}, second_of_two_absent),
        ({"repo": "org/model"}, unfinished_blob),
        ({"repo": "org/model"}, lambda snapshot: (snapshot / "config.json").write_text('{"hidden_size": 4')),
        ({"repo": "org/model"}, lambda snapshot: (snapshot / "model.safetensors").unlink()),
        ({"repo": "org/model"}, lambda snapshot: (snapshot / "config.json").unlink()),
        ({"repo": "../model"}, None),
        ({"repo": "org/model", "revision": "../.."}, None),
    ],
    ids=["no repository", "another revision", "a shard that is a dead link", "an empty shard", "a shard cut short",
         "a total the shards do not hold", "an index of no shards", "an empty weight file", "an empty file of another format", "a weight file cut short",
         "a weight file that is none", "the second of two absent", "an unfinished download", "a config cut short",
         "no weight file", "no config",
         "a name that leaves the cache", "a revision that leaves the cache"],
)  # fmt: skip
def test_weights_that_are_not_there_stop_the_run(tmp_path, request_of, weights, damage):
    snapshot = cached(tmp_path)
    if damage:
        damage(snapshot)
    doc = with_weights(tmp_path, request_of, weights)
    assert doc["verdict"] == "blocked" and doc["weights"]["status"] == "missing", doc["weights"]
    assert "fetch_weights" in [fix["code"] for fix in doc["fixes"]]


def test_a_complete_set_of_shards_is_present_and_says_what_was_not_checked(tmp_path, request_of):
    shards(cached(tmp_path), total=8)
    doc = with_weights(tmp_path, request_of)
    assert doc["weights"]["status"] == "present", doc["weights"]
    assert "no tensor data is read or hashed" in doc["weights"]["checked"]


def test_the_document_names_the_request_file_it_answers(tmp_path, request_of):
    out = tmp_path / "preflight.json"
    assert command(tmp_path, request_of(), "check", "--out", str(out)) == 0
    written = (tmp_path / "request.json").read_bytes()
    assert json.loads(out.read_text())["request_file_sha256"] == hashlib.sha256(written).hexdigest()


def test_a_gated_model_card_stops_the_run_until_the_request_accepts_it(tmp_path, request_of):
    cached(tmp_path, card="---\nlicense: other\nlicense_name: vendor-terms\nextra_gated_prompt: agree\n---\n")
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "blocked" and doc["weights"]["status"] == "restricted", doc["weights"]
    assert "accept_license" in [fix["code"] for fix in doc["fixes"]]
    accepted = with_weights(tmp_path, request_of, accepted_licenses=["org/model"])
    assert accepted["verdict"] == "pass" and accepted["weights"]["repos"][0]["license"] == "vendor-terms"


def test_the_recipes_draft_model_is_looked_for_too(tmp_path, request_of):
    cached(tmp_path)
    config = json.dumps({"method": "eagle3", "model": "org/draft", "revision": "3" * 40})
    (tmp_path / "recipe.json").write_text(json.dumps(recipe("--speculative-config", config)))
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "blocked", doc["why"]
    assert [(w["role"], w["status"]) for w in doc["weights"]["repos"]] == [
        ("model", "present"),
        ("draft", "missing"),
    ]
    cached(tmp_path, "org/draft", "3" * 40)
    assert with_weights(tmp_path, request_of)["verdict"] == "pass"


def test_weights_not_seen_here_are_looked_for_on_the_machine(tmp_path, request_of, capsys):
    out = tmp_path / "preflight.json"
    request = request_of(weights={"repo": "org/model"}, hub=str(tmp_path / "hub"))
    assert command(tmp_path, request, "check", "--out", str(out)) == 0
    doc = json.loads(out.read_text())
    assert doc["weights"]["status"] == "deferred" and "weights" in [w["id"] for w in doc["warnings"]]
    assert command(tmp_path, request, "weights") == 3
    cached(tmp_path)
    assert command(tmp_path, request, "weights") == 0
    assert "weights: present" in capsys.readouterr().out
    assert command(tmp_path, request_of(), "weights", "--hub", str(tmp_path / "hub")) == 3  # none is named


def test_weights_that_moved_to_another_revision_do_not_verify(tmp_path, request_of, capsys):
    out = tmp_path / "preflight.json"
    snapshot = cached(tmp_path)
    request = request_of(weights={"repo": "org/model"}, hub=str(tmp_path / "hub"))
    assert command(tmp_path, request, "check", "--out", str(out)) == 0
    cached(tmp_path, revision="4" * 40)
    assert snapshot.is_dir()
    assert command(tmp_path, request, "verify", "--preflight", str(out)) == 3
    assert "is now at revision" in capsys.readouterr().err


def checkouts(doc):
    return {label: (held["state"], [f"{c['path']} ({c['how']})" for c in held["changes"]])
            for label, held in doc["checkouts"].items()}  # fmt: skip


def append(root, path, text="\n# changed\n"):
    with open(root / path, "a") as file:
        file.write(text)


OP = "aiter/ops/gemm.py"
SELECTOR = "aklr/plugins/aiter/provider/gemm/selector.py"


def unstaged(root, path):
    append(root, path)


def staged(root, path):
    append(root, path)
    git(root, "add", path)


def untracked(root, path):
    put(root, str(pathlib.Path(path).with_name("extra.py")), "def extra():\n    return 1\n")


def deleted(root, path):
    (root / path).unlink()


def hidden(flag):
    def change(root, path):
        git(root, "update-index", flag, path)
        append(root, path)

    return change


def ignored_module(root, path):
    put(root, ".git/info/exclude", "generated.py\n")
    put(root, str(pathlib.Path(path).with_name("generated.py")), "X = 1\n")


@pytest.mark.parametrize("name, path", [("aiter", OP), ("aklr", SELECTOR)])
@pytest.mark.parametrize(
    "change, how",
    [
        (unstaged, "unstaged"),
        (staged, "staged"),
        (untracked, "untracked"),
        (deleted, "deleted"),
        (hidden("--assume-unchanged"), "unstaged"),
        (hidden("--skip-worktree"), "unstaged"),
        (ignored_module, "ignored by git and importable"),
    ],
    ids=[
        "unstaged",
        "staged",
        "untracked",
        "deleted",
        "assumed unchanged",
        "skipped by the index",
        "ignored module",
    ],
)
def test_a_source_that_differs_from_its_commit_neither_passes_nor_blames_a_dependency(
    request_of, tmp_path, name, path, change, how
):
    request = request_of()
    clean = preflight.evaluate(request)
    assert clean["verdict"] == "pass", clean["why"]
    change(tmp_path / name, path)
    doc = preflight.evaluate(request)
    assert doc["verdict"] == "blocked", doc["why"]
    check = "aklr_checkout" if name == "aklr" else "aiter_checkout"
    (failed,) = [row for row in doc["checks"] if row["id"] == check]
    assert not failed["ok"] and f"({how})" in failed["why"], failed
    codes = [fix["code"] for fix in doc["fixes"]] + [p["fix"]["code"] for p in doc["paths"] if p["fix"]]
    assert "clean_checkout" in codes and "upstream" not in codes, codes
    with pytest.raises(preflight.PreflightError):
        preflight.verify(clean, request)


def build_leftovers(root):
    put(root, ".git/info/exclude", "_version.py\n*.so\nbuild/\n*.egg-info/\n.venv/\n")
    package = "aiter" if (root / "aiter").is_dir() else "aklr"
    put(root, f"{package}/__pycache__/gemm.cpython-312.pyc", "compiled")
    put(root, f"{package}/_version.py", "version = '1'\n")
    put(root, f"{package}/_kernels.so", "object code")
    put(root, f"{package}/jit/build/module/kernel.cpp", "// generated\n")
    put(root, f"{package}/jit/build/module/loader.py", "X = 1\n")
    put(root, f"{package}.egg-info/SOURCES.txt", "a list\n")
    put(root, ".venv/lib/site.py", "X = 1\n")
    with open(root / ".git" / "info" / "exclude", "a") as file:
        file.write(f"{package}_meta/\n")
    put(root, f"{package}_meta/__init__.py", "")
    put(root, f"{package}_meta/gradlib/copy.py", "def (:\n")
    put(root, "notes.md", "not a source file\n")


def test_what_a_build_leaves_is_no_change(request_of, tmp_path):
    request = request_of()
    clean = preflight.evaluate(request)
    for name in ("aiter", "aklr"):
        build_leftovers(tmp_path / name)
    doc = preflight.evaluate(request)
    assert doc["verdict"] == "pass", doc["why"]
    assert {state for state, _ in checkouts(doc).values()} == {"clean"}, checkouts(doc)
    assert preflight.verify(clean, request)


@pytest.mark.parametrize("name", ["aiter", "aklr"])
def test_a_source_that_is_no_checkout_is_not_taken_for_clean(request_of, tmp_path, name):
    request = request_of()
    (tmp_path / name / ".git").rename(tmp_path / "moved-away")
    doc = preflight.evaluate(request)
    assert doc["verdict"] == "blocked", doc["why"]
    label = "aklr" if name == "aklr" else "aiter image"
    assert doc["checkouts"][label]["state"] == "unverified", doc["checkouts"]
    assert "upstream" not in [fix["code"] for fix in doc["fixes"]]


def test_a_commit_the_request_names_has_to_be_the_one_checked_out(request_of):
    doc = preflight.evaluate(request_of(aklr_commit="0" * 40))
    assert doc["verdict"] == "blocked" and "the request says 000000000000" in doc["why"], doc["why"]


def test_a_dependency_is_not_blamed_while_aklr_is_not_its_commit(request_of, tmp_path):
    put(tmp_path / "aiter", OP, NO_ROUTE)
    request = request_of(paths=[{"op": "gemm"}])
    assert preflight.evaluate(request)["paths"][0]["fix"]["code"] == "upstream"
    append(tmp_path / "aklr", SELECTOR)
    doc = preflight.evaluate(request)
    assert doc["paths"][0]["fix"]["code"] == "clean_checkout"
    assert "upstream" not in [fix["code"] for fix in doc["fixes"]]


def test_a_submodule_counts_with_what_is_in_it(request_of, tmp_path):
    vendor = tmp_path / "vendor"
    put(vendor, "helper.py", "def helper():\n    return 1\n")
    committed(vendor)
    request_of()
    git(tmp_path / "aiter", "submodule", "add", "-q", str(vendor), "3rdparty/vendor")
    request = request_of()
    clean = preflight.evaluate(request)
    assert clean["verdict"] == "pass", clean["why"]
    append(tmp_path / "aiter" / "3rdparty/vendor", "helper.py")
    doc = preflight.evaluate(request)
    assert doc["verdict"] == "blocked", doc["why"]
    assert "3rdparty/vendor/helper.py (unstaged)" in checkouts(doc)["aiter image"][1], checkouts(doc)


def test_the_checks_own_files_may_lie_in_the_checkout(request_of, tmp_path, capsys):
    request = request_of()
    (tmp_path / "aklr" / "request.json").write_text(json.dumps(request))
    out = tmp_path / "aklr" / "preflight.json"
    named = ["--request", str(tmp_path / "aklr" / "request.json")]
    assert preflight.main(["check", *named, "--out", str(out)]) == 0, capsys.readouterr()
    assert preflight.main(["verify", *named, "--preflight", str(out)]) == 0, capsys.readouterr()


@pytest.mark.parametrize("name", ["aiter", "aklr"])
def test_a_receipt_is_bound_to_the_commit_it_was_made_at(request_of, tmp_path, name):
    request = request_of(aklr_commit=None)
    clean = preflight.evaluate(request)
    assert clean["verdict"] == "pass", clean["why"]
    label = "aklr" if name == "aklr" else "aiter image"
    held = clean["inputs"]["checkouts"][label]
    assert (held["head"], held["state"]) == (git(tmp_path / name, "rev-parse", "HEAD"), "clean"), held
    assert len(held["sha256"]) == 64, held
    put(tmp_path / name, "docs/note.py", "X = 1\n")
    git(tmp_path / name, "add", "-A")
    git(tmp_path / name, "commit", "-qm", "later")
    with pytest.raises(preflight.PreflightError):
        preflight.verify(clean, request)


def test_a_source_the_check_does_not_parse_counts_too(request_of, tmp_path):
    request_of()
    put(tmp_path / "aiter", "csrc/kernel.cpp", "// one\n")
    git(tmp_path / "aiter", "add", "-A")
    git(tmp_path / "aiter", "commit", "-qm", "kernel")
    at = git(tmp_path / "aiter", "rev-parse", "HEAD")
    before = preflight.checkout.checkout_state(tmp_path / "aiter", ["aiter"])
    append(tmp_path / "aiter", "csrc/kernel.cpp", "// two\n")
    after = preflight.checkout.checkout_state(tmp_path / "aiter", ["aiter"])
    assert (before["state"], after["state"], after["head"]) == ("clean", "changed", at), after
    assert before["sha256"] != after["sha256"]


def test_links_and_repositories_that_were_dropped_in_count(request_of, tmp_path):
    request_of()
    root = tmp_path / "aiter"
    (root / "aiter" / "dropped").symlink_to(tmp_path / "recipe.json")
    put(root / "aiter" / "other", "x.py", "X = 1\n")
    committed(root / "aiter" / "other")
    state = preflight.checkout.checkout_state(root, ["aiter"])
    assert {(c["path"], c["how"]) for c in state["changes"]} == {
        ("aiter/dropped", "untracked"),
        ("aiter/other/", "untracked repository"),
    }, state


def test_a_submodule_elsewhere_or_without_its_repository(request_of, tmp_path):
    vendor = tmp_path / "vendor"
    put(vendor, "helper.py", "X = 1\n")
    committed(vendor)
    request_of()
    root = tmp_path / "aiter"
    git(root, "submodule", "add", "-q", str(vendor), "3rdparty/vendor")
    git(root, "commit", "-qm", "vendor")
    held = root / "3rdparty" / "vendor"
    assert preflight.checkout.checkout_state(root, ["aiter"])["state"] == "clean"
    put(held, "more.py", "Y = 1\n")
    git(held, "add", "-A")
    git(held, "commit", "-qm", "moved")
    moved = preflight.checkout.checkout_state(root, ["aiter"])
    assert ("3rdparty/vendor", "submodule at another commit") in {
        (c["path"], c["how"]) for c in moved["changes"]
    }
    (held / ".git").rename(tmp_path / "moved-away")
    assert preflight.checkout.checkout_state(root, ["aiter"])["state"] == "unverified"


def test_a_packaging_copy_beside_the_source_is_not_read(request_of, tmp_path):
    put(tmp_path / "aiter", OP, NO_ROUTE)
    request = request_of(paths=[{"op": "gemm"}])
    build_leftovers(tmp_path / "aiter")
    doc = preflight.evaluate(request)
    assert doc["paths"][0]["fix"]["code"] == "upstream", doc["paths"][0]


def front(body):
    return f"---\n{body}\n---\n"


# front matter that names no license, however it is written
NOT_VERIFIED = {
    "no model card": None,
    "no front matter": "# A model\nlicense: mit\n",
    "front matter never closed": "---\nlanguage: en\n\n# A model\nlicense: mit\n",
    "a heading that only starts like front matter": "----\nlicense: mit\n----\n",
    **{
        name: front(body)
        for name, body in {
            "no license field": "language: en",
            "empty field": "license:\nlanguage: en",
            "comment only": "license: # pending",
            "unknown with a comment": "license: unknown # not known",
            "blank in quotes": 'license: "  "',
            "null": "license: null",
            "tilde": "license: ~",
            "pending": "license: Pending",
            "n/a": "license: N/A",
            "a number": "license: 2",
            "a sentence": "license: see the file LICENSE",
            "other, not named": "license: other\nlicense_link: LICENSE",
            "other, named unknown": "license: other\nlicense_name: unknown",
            "other, name empty": "license: other\nlicense_name:",
            "empty list": "license: []",
            "inline list of placeholders": "license: [other, unknown]",
            "block list of placeholders": "license:\n  - unknown\n  - other",
            "block text": "license: |\n  mit",
            "folded text": "license: >-\n  mit",
            "mapping": "license: {name: mit}",
            "block mapping": "license:\n  name: mit",
            "anchor": "license: &a mit",
            "tag": "license: !!str mit",
            "nested list": "license:\n- - mit",
            "list open over lines": "license: [mit,\n  apache-2.0]",
            "value over two lines": "license: mit\n  with more terms",
            "two different entries": "license: apache-2.0\nlicense: mit",
            "under another mapping": "base:\n  license: mit",
            "no space after the colon": "license:mit",
            "quote open over lines": 'title: "a model\nlicense: mit\nauthor: b"',
            "a line that is no yaml key": "license: mit\nnot a key",
        }.items()
    },
}


@pytest.mark.parametrize("card", NOT_VERIFIED.values(), ids=NOT_VERIFIED.keys())
def test_weights_whose_license_is_not_verified_are_not_taken_until_accepted(
    tmp_path, request_of, capsys, card
):
    cached(tmp_path, card=card)
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "blocked" and doc["weights"]["status"] == "restricted", doc["weights"]
    assert "org/model" in doc["why"] and "license is not verified" in doc["why"], doc["why"]
    assert "accept_license" in [fix["code"] for fix in doc["fixes"]]
    request = request_of(weights={"repo": "org/model"}, hub=str(tmp_path / "hub"))
    assert command(tmp_path, request, "weights") != 0
    assert "org/model: " in (said := capsys.readouterr().out) and "license is not verified" in said, said
    accepted = with_weights(tmp_path, request_of, accepted_licenses=["org/model"])
    assert accepted["verdict"] == "pass" and accepted["weights"]["repos"][0]["license"] is None, accepted[
        "why"
    ]
    assert command(tmp_path, request | {"accepted_licenses": ["org/model"]}, "weights") == 0


VERIFIED = {
    "named": (front("license: mit"), "mit"),
    "quoted with a comment": (front('license: "apache-2.0"  # as upstream'), "apache-2.0"),
    "plain with a comment": (front("license: mit  # as upstream"), "mit"),
    "other, named": (front("license: other\nlicense_name: vendor-terms"), "vendor-terms"),
    "block list": (front("license:\n- apache-2.0\n- mit"), "apache-2.0, mit"),
    "inline list": (front("license: [mit, 'apache-2.0']"), "mit, apache-2.0"),
    "list with a placeholder": (front("license:\n - other\n - mit"), "mit"),
    "same entry twice": (front("license: mit\nlicense: mit"), "mit"),
    "beside nested fields": (front("model-index:\n- name: a\n  license: unknown\nlicense: mit"), "mit"),
    "byte order mark and CRLF": ("\ufeff" + front("license: mit").replace("\n", "\r\n"), "mit"),
}


@pytest.mark.parametrize("card, name", VERIFIED.values(), ids=VERIFIED.keys())
def test_a_license_the_model_card_names_is_enough(tmp_path, request_of, card, name):
    cached(tmp_path, card=card)
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "pass" and doc["weights"]["repos"][0]["license"] == name, doc["why"]


@pytest.mark.parametrize(
    "repo, accepted", [("org/model", "org/model"), ("org/model", "org/model-large"), ("o", "org/model")]
)
def test_accepted_licenses_that_is_no_list_accepts_nothing(tmp_path, request_of, repo, accepted):
    cached(tmp_path, repo, card=None)
    doc = with_weights(tmp_path, request_of, {"repo": repo}, accepted_licenses=accepted)
    assert doc["verdict"] == "blocked" and doc["weights"]["status"] == "restricted", doc["weights"]


def test_a_gate_is_still_a_gate_when_the_front_matter_is_never_closed(tmp_path, request_of):
    cached(tmp_path, card="---\nlicense: mit\nextra_gated_prompt: agree\n")
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "blocked" and "gates access" in doc["why"], doc["why"]


def test_a_draft_model_needs_a_license_too(tmp_path, request_of):
    cached(tmp_path)
    cached(tmp_path, "org/draft", "3" * 40, card=front("license: [unknown]"))
    config = json.dumps({"method": "eagle3", "model": "org/draft", "revision": "3" * 40})
    (tmp_path / "recipe.json").write_text(json.dumps(recipe("--speculative-config", config)))
    doc = with_weights(tmp_path, request_of)
    assert doc["verdict"] == "blocked" and "org/draft" in doc["why"], doc["why"]
    assert [(w["role"], w["status"]) for w in doc["weights"]["repos"]] == [
        ("model", "present"),
        ("draft", "restricted"),
    ]
    assert with_weights(tmp_path, request_of, accepted_licenses=["org/draft"])["verdict"] == "pass"


@pytest.mark.parametrize("paths", [None, [{"routes": "sglang"}]], ids=["every path", "routes only"])
def test_a_capture_runs_with_every_contract_on(request_of, paths):
    changed = {"purpose": "capture"} | ({"paths": paths} if paths else {})
    env = {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"}
    assert preflight.evaluate(request_of(env=env | {"AKLR_DISABLE": "0"}, **changed))["verdict"] == "pass"
    doc = preflight.evaluate(request_of(env=env | {"AKLR_DISABLE": "gemm@1.0"}, **changed))
    assert doc["verdict"] == "blocked" and "plugin" in not_verified(doc), doc["why"]
    assert "AKLR_DISABLE turns off gemm@1.0" in doc["why"], doc["why"]


@pytest.mark.parametrize("purpose", ["takeover", "capture", "replay", "control"])
def test_an_aiter_that_was_not_read_is_not_verified(tmp_path, request_of, purpose):
    env = {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"}
    env |= {"AKLR_DISABLE": "1"} if purpose == "control" else {}
    sources = {"aiter": str(tmp_path / "aiter"), "aiter_image": str(tmp_path / "absent")}
    read = preflight.evaluate(request_of(purpose=purpose, env=env))
    assert read["verified"]["aiter"]["ok"], read["why"]
    doc = preflight.evaluate(request_of(purpose=purpose, env=env, sources=sources))
    assert doc["verdict"] == "blocked" and "aiter" in not_verified(doc), doc["why"]


def test_a_value_the_request_and_the_recipe_disagree_on_is_not_written_down(tmp_path, request_of):
    made = recipe()
    made["launch"]["env"] |= {"HF_TOKEN": "", "MODE": "recipe-says"}
    (tmp_path / "recipe.json").write_text(json.dumps(made))
    env = {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"}
    doc = preflight.evaluate(request_of(env=env | {"HF_TOKEN": "made-up-credential", "MODE": "run-says"}))
    assert doc["verdict"] == "blocked" and "server_params" in not_verified(doc), doc["why"]
    assert "HF_TOKEN" in doc["why"] or any("HF_TOKEN" in row["why"] for row in doc["checks"]), doc["checks"]
    written = json.dumps(doc)
    assert not [value for value in ("made-up-credential", "run-says", "recipe-says") if value in written]
