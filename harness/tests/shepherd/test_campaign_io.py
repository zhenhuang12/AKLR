import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "automations/shepherd/optimize-and-deliver-kernels/campaign/campaign_io.py"
)
WORKLOAD = SCRIPT.parents[1] / "workload.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"


def run(*args, code=0):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )
    assert result.returncode == code, result.stderr
    return result.stdout


def spec(tmp_path, **more):
    value = {
        "id": "5-b1-c0",
        "card": 3,
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 1.5,
        "model": "claude-opus-5-5",
        "gate": [{"kind": "performance", "metric": "speedup", "op": "at_least", "value": 1.2}],
        "plateau_rounds": 3,
        **more,
    }
    (tmp_path / "spec.json").write_text(json.dumps(value))
    return tmp_path / "spec.json"


def clone(tmp_path, sources=()):
    root = tmp_path / "clone"
    (root / SCHEMA).parent.mkdir(parents=True)
    workloads = [{"axes": {"m": m}, "speedup": 2.0, "microseconds": 9.0} for m in (1, 2, 512)]
    (root / SCHEMA).write_text(json.dumps({"kernel": {"sources": list(sources)}, "workloads": workloads}))
    for name in sources:
        (root / SCHEMA).with_name(name).write_text("# kernel\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root, git


def test_the_schema_file_holds_the_targets_points_and_no_measurement(tmp_path):
    root, _ = clone(tmp_path)
    points = [{"m": 1}, {"m": 2}]
    path = Path(
        run(
            "schema", spec(tmp_path, target={"schema": SCHEMA, "points": points}), root, tmp_path / "t"
        ).strip()
    )
    assert path.parts[-5:] == Path(SCHEMA).parts[-5:] and root not in path.parents
    assert json.loads(path.read_text())["workloads"] == [{"axes": {"m": 1}}, {"axes": {"m": 2}}]
    run(
        "schema",
        spec(tmp_path, target={"schema": SCHEMA, "points": [{"m": 3}]}),
        root,
        tmp_path / "u",
        code=2,
    )
    run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "v", code=2)


def test_a_reoptimization_starts_from_the_kernel_the_schema_has(tmp_path):
    root, _ = clone(tmp_path, sources=["kernel.py"])
    run("schema", spec(tmp_path), root, tmp_path / "new", code=2)
    path = Path(run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "t").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "t/starting_kernel/kernel.py").read_text() == "# kernel\n"


def test_env_and_specs(tmp_path):
    assert run("env", spec(tmp_path)).splitlines() == [
        "CARD=3",
        "BACKEND=flydsl",
        "MODE=new",
        "LOOP_HOURS=1.5",
        "MODEL=claude-opus-5-5",
        f"SCHEMA_PATH={SCHEMA}",
        "NAME=name",
    ]
    (tmp_path / "specs.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    assert run("specs", tmp_path / "specs.json", tmp_path).split() == ["a", "b"]
    assert json.loads((tmp_path / "b.json").read_text()) == {"id": "b"}


def test_the_result_is_the_stage_the_files_show(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task/workspace/forge_experiments").mkdir(parents=True)

    def result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    def steps(*ended):
        lines = [json.dumps({"stage": name, "exit_code": code}) for name, code in ended]
        (run_dir / "stages.jsonl").write_text("\n".join(lines))

    assert result()["stage"] == "started"
    steps(("prepare", 1))
    assert result()["stage"] == "started"
    steps(("prepare", 0), ("agent", 0))
    (run_dir / "task/baseline.json").write_text('{"m=1": 9.0}')
    (run_dir / "report.md").write_text("all Points 3x faster")
    assert (result()["stage"], result()["baseline"]) == ("prepare", {"m=1": 9.0})
    (run_dir / "task/forge_loop.log").write_text("round 1 kept\n")
    assert result()["stage"] == "loop"
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    delivered = result()
    assert (delivered["stage"], delivered["commits"]) == ("finalize", 1)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert delivered["head"] == head
    assert delivered["changed_files"] == [str(Path(SCHEMA).with_name("kernel.py"))]
    steps(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 0), ("stress", 0))
    (run_dir / "stress.log").write_text("stress: FAIL\n")
    assert result()["stage"] == "finalize"
    (run_dir / "stress.log").write_text("...\nstress: PASS\n")
    assert result()["stage"] == "validated"
    steps(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 1), ("stress", 0))
    assert (result()["stage"], result()["checks"]["validate"]) == ("finalize", 1)


def test_the_result_says_why_the_loop_ended_and_a_commit_of_knowledge_alone_delivers_no_kernel(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "stages.jsonl").write_text(json.dumps({"stage": "prepare", "exit_code": 0}))
    (run_dir / "task/forge_loop.log").write_text("round 4: no gain\n")

    def result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    assert result()["ended"] is None
    (run_dir / "ended").write_text("plateau\n")
    assert result()["ended"] == "plateau"
    (run_dir / "ended").write_text("tired")
    assert result()["ended"] is None
    page = root / "harness/skills/kernel-optimization-book/flydsl/split_k.md"
    page.parent.mkdir(parents=True)
    page.write_text("split-K pays below m=64\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "knowledge"], check=True)
    learned = result()
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (learned["stage"], learned["knowledge_commit"]) == ("loop", head)
    assert learned["changed_files"] == ["harness/skills/kernel-optimization-book/flydsl/split_k.md"]
    assert learned["gate"] == [{"kind": "performance", "metric": "speedup", "op": "at_least", "value": 1.2}]
    assert "goal" not in learned
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    rejected = result()
    assert (rejected["stage"], rejected["knowledge_commit"]) == ("finalize", head)


def test_a_loop_that_ended_without_saying_why_used_its_hours(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "task/forge_loop.log").write_text("round 3\n")
    steps = [{"stage": "prepare", "exit_code": 0}, {"stage": "agent", "exit_code": 124}]
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] is None
    steps[1]["exit_code"] = 0
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == "hours"


def test_a_campaign_whose_start_cannot_be_fetched_fails_instead_of_starting_from_main(tmp_path):
    root, _ = clone(tmp_path)
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "carry", root, tmp_path / "gone", "c" * 40],
        capture_output=True,
        text=True,
        env={**os.environ, "RETRY_PAUSE": "0"},
    )
    assert done.returncode == 2 and "cannot start from" in done.stderr


POD = SCRIPT.parent / "entrypoint.sh"
SPECS = [
    {
        "id": "shepherd-5-1-c0",
        "card": 0,
        "target": {"schema": SCHEMA, "points": None},
        "model": "claude-opus-5-5",
    }
]


def pod_log(tmp_path, worker, minutes="1", secret=True, code=0):
    folder = tmp_path / "campaign"
    folder.mkdir(exist_ok=True)
    for path in (POD, SCRIPT):
        shutil.copy(path, folder)
    (folder / "run_campaigns.sh").write_text(worker)
    (folder / "beside.txt").write_text("rides along\n")
    secrets = tmp_path / "secrets"
    if secret:
        (secrets / "model-access").mkdir(parents=True, exist_ok=True)
        (secrets / "model-access/ANTHROPIC_API_KEY").write_text("model-key\n")
        (secrets / "model-access/ANTHROPIC_BASE_URL").write_text("https://gateway/Anthropic\n")
    printed = tmp_path / "pod.log"
    with printed.open("w") as log:
        result = subprocess.run(
            ["bash", str(folder / "entrypoint.sh")],
            env={
                **os.environ,
                "SHEPHERD_SECRETS": str(secrets),
                "SHEPHERD_MODEL_SECRET": "model-access",
                "SHEPHERD_ISSUE": "5",
                "SHEPHERD_WORKLOAD": "shepherd-5-1",
                "SHEPHERD_CAMPAIGNS": json.dumps(SPECS),
                "TIMEOUT_MINUTES": minutes,
                "POD_LOG": str(printed),
                "GIT_CONFIG_SYSTEM": str(tmp_path / "gitconfig"),
            },
            stdout=log,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    text = printed.read_text()
    assert result.returncode == (1 if "SHEPHERD_ERROR" in text else code), result.stderr + text
    assert "model-key" not in text
    return text


def test_the_pod_gives_the_worker_its_folder_the_specs_and_the_model_from_the_mounted_secret(tmp_path):
    log = pod_log(
        tmp_path,
        'cat "$INPUT/specs.json"; echo; cat "$INPUT/beside.txt"; echo "$ANTHROPIC_BASE_URL $ANTHROPIC_SMALL_FAST_MODEL";'
        ' echo "${ANTHROPIC_CUSTOM_HEADERS%%:*} ${#ANTHROPIC_API_KEY}"; exit 3',
        code=3,
    )
    output = [line[7:] for line in log.splitlines() if line.startswith("step | ")]
    assert [(s["id"], s["card"]) for s in json.loads(output[0])] == [("shepherd-5-1-c0", 0)]
    assert output[1:] == [
        "rides along",
        "https://gateway/Anthropic claude-opus-5-5",
        "Ocp-Apim-Subscription-Key 9",
    ]
    assert [line.split()[1:] for line in log.splitlines() if line.startswith("SHEPHERD_DONE ")] == [["3"]]


def test_a_pod_without_the_models_secret_says_so_and_runs_nothing(tmp_path):
    log = pod_log(tmp_path, "echo ran", secret=False)
    assert "step | " not in log and "SHEPHERD_DONE" not in log
    assert [
        line for line in log.splitlines() if line.startswith("SHEPHERD_ERROR ") and "model-access" in line
    ]


def test_the_pod_stops_a_worker_at_its_limit(tmp_path):
    log = pod_log(tmp_path, "sleep 30", minutes="0.02", code=124)
    assert [line.split()[1] for line in log.splitlines() if line.startswith("SHEPHERD_DONE ")] == ["124"]


def test_the_pod_prints_a_workers_line_while_the_worker_still_runs(tmp_path):
    log = pod_log(tmp_path, 'echo early; sleep 2; grep -q "^step | early" "$POD_LOG" && echo "seen in time"')
    assert "step | seen in time" in log


def test_what_the_pod_prints_at_its_end_is_what_results_unpacks(tmp_path):
    worker = """
    mkdir -p "$OUTPUT/shepherd-5-1-c0" "$OUTPUT/workload"
    echo '{"stage": "loop"}' > "$OUTPUT/shepherd-5-1-c0/result.json"
    head -c 30000 /dev/urandom | base64 > "$OUTPUT/shepherd-5-1-c0/changes.patch"
    echo tail > "$OUTPUT/shepherd-5-1-c0/log_tail.txt"
    echo '{"stage": "campaigns"}' > "$OUTPUT/workload/workload.json"
    echo "SHEPHERD_RESULT_BEGIN shepherd-5-1-c0 $(printf 0%.0s {1..64}) 1"
    """
    log = pod_log(tmp_path, worker)
    assert "SHEPHERD_DONE 0" in log.splitlines()
    found = importlib.util.spec_from_file_location("shepherd_workload", WORKLOAD)
    workload = importlib.util.module_from_spec(found)
    found.loader.exec_module(workload)
    lines = [f"2026-01-01T00:00:00Z host-1 {n} {line}" for n, line in enumerate(log.splitlines())]
    blocks, code, error = workload.blocks(lines)
    assert (sorted(blocks), code, error) == (["shepherd-5-1-c0", "workload"], 0, None)
    out = tmp_path / "results"
    returned = {name: workload.unpack(archive, out / name, 1 << 20) for name, archive in blocks.items()}
    assert returned == {
        "shepherd-5-1-c0": ["changes.patch", "log_tail.txt", "result.json"],
        "workload": ["workload.json"],
    }
    assert json.loads((out / "shepherd-5-1-c0/result.json").read_text()) == {"stage": "loop"}
    assert len((out / "shepherd-5-1-c0/changes.patch").read_text()) > 30000
    assert json.loads((out / "workload/workload.json").read_text()) == {"stage": "campaigns"}


def test_the_pods_git_reads_a_folder_an_earlier_container_gave_to_the_clusters_user(tmp_path):
    log = pod_log(
        tmp_path, "env -u GIT_CONFIG_COUNT HOME=$(mktemp -d) git config --system --get-all safe.directory"
    )
    assert "step | *" in log.splitlines()
    pod_log(tmp_path, "true")
    assert (tmp_path / "gitconfig").read_text().count("directory") == 1
