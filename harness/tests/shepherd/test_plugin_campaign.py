import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from inference import plugin_worker, workload_cli
from inference.plugin_scenario import PluginScenario, PluginTarget
from inference.workload_cli import WorkloadCli

FIELDS = {
    "id": "plugin-moe",
    "workload": "m/mi355x/sglang/8k1k",
    "concurrency": 48,
    "hotspot": {"id": "moe", "call_site": "moe.py:120 forward"},
}
OP = "aklr/plugins/sglang/layers/moe_gate"
SCHEMA = "moe_gate/impls/flydsl/moe_gate_n8/0a.json"


@pytest.mark.parametrize(
    "changes", [{"hotspot": {}}, {"language": "cuda"}, {"simulate": "stopped"}, {"id": "e2e"}]
)
def test_an_invalid_target_is_refused(changes):
    with pytest.raises(ValueError):
        PluginTarget.from_dict({**FIELDS, **changes})


@pytest.fixture
def job(monkeypatch, tmp_path):
    """A job with the version checked out and an agent's change that adds an op."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("GITHUB_RUN_ID", "9")
    version = tmp_path / "version"
    (version / "aklr/plugins/sglang/layers").mkdir(parents=True)
    (version / "aklr/plugins/sglang/layers/__init__.py").touch()
    (version / "aklr/plugins/aiter/other").mkdir(parents=True)
    (version / "aklr/plugins/aiter/other/contract.py").touch()

    def git(*arguments):
        command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments]
        return subprocess.run(command, cwd=version, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "version")
    (version / OP).mkdir()
    (version / OP / "contract.py").write_text("contract\n")
    git("add", ".")
    Path("plugin").mkdir()
    Path("plugin/plugin.patch").write_text(git("diff", "--cached"))
    git("reset", "-q", "--hard")
    return tmp_path


def run(monkeypatch, exported, failing=None, **changes):
    """Run the worker, whose workload exports the given schemas. Returns the saved result."""
    commands = []

    def run_in_version(name, *command):
        commands.append(name)
        if name == "hook tests":
            Path("tested").write_text("\n".join(command))
        if name == failing:
            raise plugin_worker.StepFailed(f"{name} failed")
        if name == "export":
            for path in exported:
                file = Path(command[command.index("--to") + 1], path)
                file.parent.mkdir(parents=True)
                file.write_text('{"workloads": [{"axes": {"m": 8}}]}')

    for module in (plugin_worker, workload_cli):
        monkeypatch.setattr(module, "run_in_version", run_in_version)

    def export_calls(self, version, directory):
        commands.append("workload")
        self.calls = {"fallbacks": [{"contract": "moe_gate@1.0", "reason": "out_of_contract"}]}

    monkeypatch.setattr(WorkloadCli, "export_calls", export_calls)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps([{**FIELDS, **changes}]))
    code = plugin_worker.main()
    return code, json.loads(Path("results/plugin-moe.json").read_text()), commands


def test_an_interface_that_the_workload_calls_is_kept_with_its_schemas(job, monkeypatch):
    Path("version/aklr.egg-info").touch()
    code, result, commands = run(monkeypatch, [SCHEMA, "other/impls/flydsl/x/1.json"])
    assert code == 0 and result["goal_met"]
    assert commands == ["hook tests", "workload", "export", "export check"]
    assert result["details"]["schemas"] == {f"{OP.rsplit('/', 1)[0]}/{SCHEMA}": [{"m": 8}]}
    patch = Path("results/commit.patch").read_text()
    assert "contract.py" in patch and "0a.json" in patch and "1.json" not in patch
    assert "egg-info" not in patch


def test_an_interface_that_the_workload_does_not_call_is_not_kept(job, monkeypatch):
    code, result, _ = run(monkeypatch, ["other/impls/flydsl/x/1.json"])
    assert code == 0 and result["goal_met"] is False
    # The next try has to know where the calls went.
    assert "out_of_contract" in Path("results/calls.json").read_text()
    assert "no call reached" in result["details"]["reason"] and not Path("results/commit.patch").exists()


def test_a_failed_hook_test_ends_before_the_workload(job, monkeypatch):
    code, result, commands = run(monkeypatch, [], failing="hook tests")
    assert code == 0 and result["goal_met"] is False and commands == ["hook tests"]


def test_an_agent_that_wrote_nothing_is_no_failure_of_the_run(job, monkeypatch):
    Path("plugin/plugin.patch").unlink()
    code, result, commands = run(monkeypatch, [])
    assert code == 0 and result["goal_met"] is False and commands == []


def change_patch(path):
    """Add a file to the agent's patch."""
    with open("plugin/plugin.patch", "a") as patch:
        patch.write(f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n")
        patch.write("@@ -0,0 +1 @@\n+x\n")


@pytest.mark.parametrize("path", ["measured/settings.json", "aklr/core/x.py", "tests/conftest.py"])
def test_a_change_outside_the_plugins_is_refused_before_anything_runs(job, monkeypatch, path):
    change_patch(path)
    code, result, commands = run(monkeypatch, [SCHEMA])
    assert code == 0 and result["goal_met"] is False and commands == []
    assert path in result["details"]["reason"] and not Path("results/commit.patch").exists()


def test_the_tests_of_the_interface_run_with_the_engine_s_own(job, monkeypatch):
    change_patch("tests/plugins/sglang/test_moe_gate_route.py")
    change_patch("tests/plugins/sglang/moe_gate_cases.py")
    run(monkeypatch, [SCHEMA])
    tests = [name for name in Path("tested").read_text().splitlines() if name.endswith(".py")]
    assert tests == ["tests/plugins/sglang/test_hook.py", "tests/plugins/sglang/test_moe_gate_route.py"]


@pytest.mark.parametrize("ending, goal_met", [("success", True), ("unmet", False)])
def test_a_simulated_target_needs_neither_agent_nor_gpu(job, monkeypatch, ending, goal_met):
    Path("plugin/plugin.patch").unlink()
    _, result, commands = run(monkeypatch, [], simulate=ending)
    assert result["goal_met"] is goal_met and commands == []
    assert Path("results/commit.patch").exists() == goal_met


def test_the_report_names_the_schemas_for_the_kernel_work(job, monkeypatch):
    run(monkeypatch, [SCHEMA])
    target = PluginTarget.from_dict(FIELDS)
    columns = PluginScenario().report_columns(target, plugin_worker.Result.load(target))
    assert SCHEMA in columns["Schemas without a kernel"]
