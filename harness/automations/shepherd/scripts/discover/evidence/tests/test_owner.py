"""Whose kernel the pack says it is: the launching stacks first, then the sampled sources, never a name alone."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import evidence_pack  # noqa: E402

META = {"path": "aklr/x.json", "contract": "c"}
# names AKLR's tree has a kernel of, and two schema patterns
DEFINED = ["clear_workspace_kernel", "kernel", "kern", "k1", "gather", "reduce", "_plan_kernel", "_ug_1"]


def frame(package, rel, function="f"):
    return {"package": package, "rel": rel, "file": rel, "line": 1, "function": function}


RUNNABLE = frame("aklr", "aklr/core/runtime/builder/runnable.py", "__call__")
# AKLR's vLLM hook: on the stack of every call it wraps, those it hands back too
HOOK = frame("aklr", "aklr/plugins/vllm/__init__.py", "_execute")
SGLANG = frame("sglang", "sglang/kernels/ops/x.py")


def stack(*frames, ops=(), launches=1):
    return {"frames": list(frames), "ops": list(ops), "launches": launches}


@pytest.fixture
def owner(tmp_path):
    """owner(name, stacks, library=(names the sampled SGLang defines), aklr_files={rel: text})"""

    def ask(
        name, stacks, library=(), aklr_files=None, patterns=("*quantize*", "*swa_store_kernel*"), aiter=()
    ):
        (tmp_path / "aklr").mkdir(exist_ok=True)
        for rel, text in (aklr_files or {}).items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
        lib = tmp_path / "src" / "sglang" / "kernels"
        lib.mkdir(parents=True, exist_ok=True)
        # many lines that only mention the name, the definition after them: a common word must still be found
        (lib / "k.py").write_text(
            "".join(f"# about {n}\n" * 60 + f"def {n}(x):\n    pass\n" for n in library)
        )
        tree = {
            "exact": {},
            "writers": {},
            "shapes": [],
            "defined": {n: "aklr/x.json" for n in DEFINED},
            "patterns": [(p, META) for p in patterns],
        }
        sources = {"sglang": SimpleNamespace(root=tmp_path / "src", usable=True)}
        if aiter:
            (tmp_path / "src" / "aiter").mkdir(parents=True, exist_ok=True)
            (tmp_path / "src" / "aiter" / "k.cu").write_text(
                "".join(f"__global__ void {n}(int x) {{}}\n" for n in aiter)
            )
            sources["aiter"] = SimpleNamespace(root=tmp_path / "src", usable=True)
        evidence_pack.HELD.clear()
        return evidence_pack.origin_of(name, name, tree, sources, tmp_path, stacks)

    return ask


@pytest.mark.parametrize("stacks", [[stack(SGLANG)], []], ids=["from-sglang", "no-stack"])
def test_a_schemas_pattern_does_not_take_the_frameworks_kernel(owner, stacks):
    said = owner("_dequantize_k_cache_paged_kernel", stacks, library=["_dequantize_k_cache_paged_kernel"])
    assert said["kind"] == "framework"
    assert said["aklr_schema_match"]["how"] == "name pattern"  # kept, as a clue


def test_a_pattern_no_source_and_no_stack_back_is_unknown(owner):
    said = owner("_quantize_something", [])
    assert said["kind"] == "unknown" and "Missing: a launch with a stack" in said["basis"]


@pytest.mark.parametrize("name", ["kernel_0", "kern_0", "k1", "gather", "reduce", "clear_workspace_kernel_0"])
def test_a_name_both_define_is_settled_by_the_stack_only(owner, name):
    stem = name.removesuffix("_0")
    assert owner(name, [stack(SGLANG)], library=[stem])["kind"] == "framework"
    assert owner(name, [stack(RUNNABLE, HOOK, SGLANG)], library=[stem])["kind"] == "aklr_schema"
    said = owner(name, [], library=[stem])
    assert said["kind"] == "unknown" and "sglang define it too" in said["basis"]


def test_aklrs_own_kernel_without_a_stack_is_unknown_not_aklrs(owner):
    said = owner("_ug_1", [])
    assert said["kind"] == "unknown" and "no sampled source defines it" in said["basis"]


def test_a_hook_frame_of_aklrs_is_no_emission(owner):
    said = owner("kernel_0", [stack(SGLANG, HOOK)], library=["kernel"])
    assert said["kind"] == "framework"


@pytest.mark.parametrize("op", ["aten::copy_", "nccl:all_reduce"])
def test_what_torch_launches_inside_a_runnable_is_not_aklrs(owner, op):
    said = owner("__amd_rocclr_copyBuffer.kd", [stack(RUNNABLE, ops=[op])])
    assert said["kind"] != "aklr_schema"


def test_launches_partly_through_the_runnable_are_not_settled(owner):
    said = owner("kernel_0", [stack(RUNNABLE, launches=3), stack(SGLANG, launches=2)], library=["kernel"])
    assert said["kind"] == "unknown" and "3 of 5" in said["basis"]


# a monokernel as glm53's: a layer file of AKLR's launches, through FlyDSL's and AKLR's compile wrappers, a kernel
# another of AKLR's files defines
LAYER = frame("aklr", "aklr/plugins/sglang/monokernels/glm53/layer.py", "forward")
OPS = {"aklr/plugins/sglang/monokernels/common/ops.py": "def mono_gate_up(x):\n    pass\n"}
JIT_WRAP = frame("aklr", "aklr/core/jit/flydsl_cache.py", "__call__")
AITER_WRAP = frame("aiter", "aiter/jit/core.py", "wrapper")
FLYDSL = frame("other", None, "__call__")


@pytest.mark.parametrize("wrappers", [[FLYDSL, JIT_WRAP], [AITER_WRAP]], ids=["flydsl", "aiter-wrapper"])
def test_a_monokernel_aklr_launches_itself_is_aklrs_without_a_contract(owner, wrappers):
    said = owner("mono_gate_up_0", [stack(*wrappers, LAYER, SGLANG)], aklr_files=OPS)
    assert (said["kind"], said["via"]) == ("aklr_direct", "direct")
    assert said["launched_at"] == ["aklr/plugins/sglang/monokernels/glm53/layer.py:1 forward"]
    assert "no contract, nothing measured" in said["basis"]


def test_a_plugin_file_that_launches_its_own_kernel_is_direct(owner):
    rel = "aklr/plugins/vllm/models/kimi_k3/kda_prefill/_plan.py"
    said = owner(
        "_plan_kernel_0",
        [stack(frame("aklr", rel), SGLANG)],
        library=["_plan_kernel"],
        aklr_files={rel: "def _plan_kernel(x):\n    pass\n"},
    )
    # the file that launches it defines it, so the library's same name does not make it a question
    assert said["kind"] == "aklr_direct"


def test_through_the_runnable_is_told_apart_from_direct(owner):
    said = owner("kernel_0", [stack(RUNNABLE)])
    assert (said["kind"], said["via"], said["launched_at"]) == ("aklr_schema", "runnable", [])


@pytest.mark.parametrize(
    "above",
    [[HOOK], [frame("aklr", "aklr/plugins/sglang/hook.py", "serve"), LAYER]],
    ids=["hook", "route"],
)
def test_a_native_kernel_an_aklr_route_calls_stays_native(owner, above):
    said = owner("kernel_0", [stack(SGLANG, *above)], library=["kernel"])
    assert said["kind"] == "framework" and said["via"] is None


def test_a_compiled_aiter_kernel_launched_from_a_file_of_aklrs_is_aiters(owner):
    said = owner("moe_sorting_entry", [stack(AITER_WRAP, LAYER)], aklr_files=OPS, aiter=["moe_sorting_entry"])
    assert said["kind"] == "aiter" and said["via"] is None


def test_a_compiled_kernel_of_a_name_aklr_and_aiter_both_define_is_not_settled(owner):
    said = owner("mono_gate_up", [stack(AITER_WRAP, LAYER)], aklr_files=OPS, aiter=["mono_gate_up"])
    assert said["kind"] == "unknown" and "aiter define" in said["basis"]


def test_an_aiter_function_in_the_launching_place_keeps_the_kernel_native(owner):
    aiter = frame("aiter", "aiter/ops/flydsl/x.py", "launch")
    said = owner("mono_gate_up_0", [stack(aiter, LAYER)], aklr_files=OPS)
    assert said["kind"] not in ("aklr_direct", "aklr_schema")


@pytest.mark.parametrize("op", ["aten::copy_", "aiter::moe_sorting"])
def test_what_a_registered_operator_launches_from_a_file_of_aklrs_is_not_direct(owner, op):
    said = owner("mono_gate_up_0", [stack(LAYER, ops=[op])], aklr_files=OPS)
    assert said["kind"] != "aklr_direct"


def test_a_name_the_engine_defines_too_is_not_settled_from_another_of_aklrs_files(owner):
    said = owner("mono_gate_up_0", [stack(LAYER, SGLANG)], library=["mono_gate_up"], aklr_files=OPS)
    assert said["kind"] == "unknown" and "layer.py" in said["basis"] and "sglang define" in said["basis"]


def test_a_name_only_the_engine_defines_is_the_engines_even_launched_from_aklr(owner):
    said = owner("_engine_kernel_0", [stack(LAYER)], library=["_engine_kernel"], aklr_files=OPS)
    assert said["kind"] == "framework"


def test_a_pattern_that_only_contains_the_name_does_not_make_it_aklrs_to_launch(owner):
    said = owner("_dequantize_k_cache_paged_kernel", [stack(LAYER)], aklr_files=OPS)
    assert said["kind"] != "aklr_direct"


def test_a_schemas_hip_function_of_exactly_the_name_is_a_definition(owner):
    said = owner("(anonymous namespace)::swa_store_kernel(x)", [stack(AITER_WRAP, LAYER)], aklr_files=OPS)
    assert said["kind"] == "aklr_direct"


def test_runnable_and_direct_launches_of_one_kernel_count_as_direct(owner):
    said = owner("mono_gate_up_0", [stack(RUNNABLE, launches=2), stack(LAYER, launches=1)], aklr_files=OPS)
    assert said["kind"] == "aklr_direct" and "1 of 3" in said["basis"]


@pytest.mark.parametrize(
    "name",
    [
        "void (anonymous namespace)::swa_store_kernel<false>((anonymous namespace)::Params) [clone .kd]",
        "swa_store_kernel.kd",
    ],
)
def test_templates_namespaces_and_suffixes_do_not_change_the_answer(owner, name):
    assert owner(name, [stack(RUNNABLE)])["kind"] == "aklr_schema"
    assert owner(name, [stack(SGLANG)], library=["swa_store_kernel"])["kind"] == "framework"


@pytest.mark.parametrize("name, kind", [("void at::native::copy_kernel<float>(float*)", "torch")])
def test_the_names_own_namespace_comes_before_the_stack(owner, name, kind):
    assert owner(name, [stack(RUNNABLE)])["kind"] == kind


@pytest.mark.parametrize(
    "kind, frames, by",
    [
        ("aklr_direct", [LAYER, HOOK], "aklr_direct"),
        ("aklr_direct", [RUNNABLE], "aklr_kernel"),
        ("framework", [SGLANG], "native_no_route_on_stack"),
    ],
)
def test_route_decisions_count_a_direct_launch_as_aklrs(kind, frames, by):
    import route_decisions

    chain = [SimpleNamespace(file=f["rel"], function=f["function"], kernel=None, children=[]) for f in frames]
    trace = SimpleNamespace(chain=lambda correlation: chain)
    said = route_decisions.Analysis.item_entry(
        SimpleNamespace(
            hook="aklr/plugins/sglang/nowhere.py", kernels={}, targets={}, under=lambda chain: []
        ),
        {
            "id": "h01",
            "kernels": [{"name": "k"}],
            "origin": {"kind": kind},
            "stacks": [{"trace": "t.json.gz", "correlation": 1, "launches": 4}],
        },
        {"t.json.gz": trace},
    )
    assert said["launch"] == [{"by": by, "launches": 4}] and said["kernel_origin"] == kind
