from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from aklr.core.contract.registry import ContractRegistry

TOOLS = Path(__file__).resolve().parents[2] / "scripts/kernel_book"
PROVIDERS = Path(__file__).resolve().parents[3] / "aklr/plugins/aiter/provider"


@pytest.fixture
def advise():
    spec = importlib.util.spec_from_file_location("advise", TOOLS / "advise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def roofline(advise):
    return advise.roofline


def _const(raw, name):
    return raw["axes"].get(name, {}).get("value")


def _wide_gemm(contract, dtype):
    def keep(raw):
        return (
            raw["contract_id"].startswith(f"{contract}@")
            and raw["inputs"]["a"]["dtype"] == dtype
            and "batch" not in raw["axes"]
            and min(_const(raw, "n") or 0, _const(raw, "k") or 0) >= 2048
        )

    return keep


def _moe(experts_fitted):
    def keep(raw):
        return (
            raw["contract_id"].startswith("fused_moe@")
            and not raw["attrs"].get("has_expert_mask")
            and (_const(raw, "n_experts") == 513) is experts_fitted
        )

    return keep


GEMM_A8W8 = ("gemm/impls/*/gemm_a8w8_*/*.json", _wide_gemm("gemm_a8w8", "float8_e4m3fn"))
GEMM_BF16 = ("gemm/impls/*/gemm_n*/*.json", _wide_gemm("gemm", "bfloat16"))
MOE_513 = ("fused_moe/impls/*/fused_moe_*_n_experts513_*/*.json", _moe(True))
MOE_OTHER = ("fused_moe/impls/*/fused_moe_*/*.json", _moe(False))


def _schema(tmp_path, definition, workloads):
    pattern, keep = definition
    raw = next(
        (raw for path in sorted(PROVIDERS.glob(pattern)) if keep(raw := json.loads(path.read_text()))), None
    )
    assert raw is not None, f"no definition under {pattern} is of the kind this test needs"
    contract = ContractRegistry.default().for_schema_json(raw)
    point = contract.point_from_json(raw, workloads[0]["axes"])
    schema = contract.narrow(point, workloads=workloads, kernel=raw["kernel"])
    path = tmp_path / f"{raw['name']}.json"
    path.write_text(schema.schema_text())
    return path


@pytest.mark.parametrize(
    ("definition", "fitted"), [(MOE_513, True), (MOE_OTHER, False)], ids=["513 experts", "other experts"]
)
def test_the_moe_floor_is_extrapolated_off_the_513_experts_it_was_fitted_on(
    roofline, tmp_path, definition, fitted
):
    tokens = [8, 16, 32, 64, 128, 256, 320]
    path = _schema(tmp_path, definition, [{"axes": {"n_tokens": count}} for count in tokens])
    inside = [row for row in roofline.bounds(path) if 284 <= row["bytes"] / 1e6 <= 1717]
    assert inside and all(row["floor_is"] == "measured law" for row in inside)
    assert all((row["extrapolated"] == "") is fitted for row in inside)
    assert all(("513 experts" in row["extrapolated"]) is not fitted for row in inside)


@pytest.mark.parametrize(
    ("definition", "said", "unsaid"),
    [(GEMM_A8W8, "3200 TF/s (fp8)", "1749"), (GEMM_BF16, "1749 TF/s (bf16)", "3200")],
    ids=["fp8", "bf16"],
)
def test_the_floor_table_names_the_mfma_rate_of_the_ops_own_dtype(
    roofline, tmp_path, monkeypatch, capsys, definition, said, unsaid
):
    path = _schema(tmp_path, definition, [{"axes": {"m": 16384}}])
    monkeypatch.setattr(sys, "argv", ["roofline.py", str(path)])
    assert roofline.main() == 0
    rates = [line for line in capsys.readouterr().out.splitlines() if line.startswith("compute terms use")]
    assert len(rates) == 1 and said in rates[0] and unsaid not in rates[0]


@pytest.mark.parametrize(
    ("contract", "inputs", "attrs", "kind"),
    [
        ("gemm@1.0", {"a": "bfloat16"}, {}, "bf16"),
        ("bmm@1.0", {"a": "float16"}, {}, "bf16"),
        ("gemm_a8w8@1.0", {"a": "float8_e4m3fn"}, {}, "fp8"),
        ("gemm_a8w8@1.0", {"a": "int8"}, {}, "int8"),
        ("gemm_a8w8_blockwise_scaled@1.0", {"a": "float8_e5m2"}, {}, "fp8"),
        ("gemm_a4w4_mxfp4@1.0", {"a": "float4_e2m1"}, {}, "fp4"),
        ("fp8_paged_mqa_logits@1.0", {"q": "float8_e4m3fn", "kv_cache": "uint8"}, {}, "fp8"),
        ("fused_moe@1.0", {"hidden_states": "bfloat16", "w1": "float4_e2m1"}, {"act_quant": 4}, "fp4"),
        ("fused_moe@1.0", {"hidden_states": "bfloat16", "w1": "float4_e2m1"}, {"act_quant": 8}, "fp8"),
        ("rms_norm@1.0", {"x": "bfloat16"}, {}, None),
    ],
    ids=[
        "gemm",
        "bmm",
        "a8w8 fp8",
        "a8w8 int8",
        "blockwise",
        "a4w4",
        "logits",
        "moe a4w4",
        "moe a8w4",
        "no model",
    ],
)
def test_each_op_is_timed_at_the_mfma_rate_of_the_operand_its_mfmas_take(
    roofline, contract, inputs, attrs, kind
):
    raw = {
        "contract_id": contract,
        "attrs": attrs,
        "inputs": {name: {"dtype": dtype} for name, dtype in inputs.items()},
    }
    assert roofline.mfma_type(raw) == kind


def _empty_book(advise, tmp_path, monkeypatch):
    book = tmp_path / "checkout/harness/skills/kernel-optimization-book"
    (book / "cases").mkdir(parents=True)
    (book / "analysis").mkdir()
    (book / "analysis/aiter_kernels.json").write_text("{}")
    (tmp_path / "checkout/aklr/plugins").mkdir(parents=True)
    (tmp_path / "tools/cases").mkdir(parents=True)
    monkeypatch.setattr(advise, "BOOK", book)
    monkeypatch.setattr(advise, "HERE", tmp_path / "tools")
    monkeypatch.setattr(advise.book_sources, "DATA", tmp_path / "tools")


@pytest.mark.parametrize(
    ("definition", "said", "unsaid"),
    [(GEMM_A8W8, "computed at 3200 TF/s (fp8)", "bf16"), (GEMM_BF16, "computed at 1749 TF/s", "fp8")],
    ids=["fp8", "bf16"],
)
def test_the_query_tool_explains_a_compute_floor_by_the_ops_own_dtype(
    advise, tmp_path, monkeypatch, capsys, definition, said, unsaid
):
    _empty_book(advise, tmp_path, monkeypatch)
    stored = {"accuracy": "passed", "speedup": 1.2, "microseconds": 2000.0}
    path = _schema(tmp_path, definition, [{"axes": {"m": 16384}, **stored}])
    monkeypatch.setattr(sys, "argv", ["advise.py", str(path)])
    assert advise.main() == 0
    [note] = [line for line in capsys.readouterr().out.splitlines() if "Where compute sets the floor" in line]
    note = note[note.index("Where compute sets the floor") :]
    assert said in note and unsaid not in note


def test_the_query_tool_computes_the_floors_once_and_leaves_its_arguments_alone(
    advise, roofline, tmp_path, monkeypatch, capsys
):
    _empty_book(advise, tmp_path, monkeypatch)
    path = _schema(
        tmp_path, GEMM_A8W8, [{"axes": {"m": 64}, "accuracy": "passed", "speedup": 1.2, "microseconds": 12.0}]
    )
    times = tmp_path / "times.json"
    times.write_text(json.dumps({"m=64": 0.010}))
    argv = ["advise.py", str(path), "--times", str(times), "--top", "3"]
    monkeypatch.setattr(sys, "argv", list(argv))
    calls = []
    bounds = roofline.bounds
    monkeypatch.setattr(roofline, "bounds", lambda schema: calls.append(schema) or bounds(schema))
    assert advise.main() == 0
    assert sys.argv == argv and len(calls) == 1
    out = capsys.readouterr().out
    assert "attainment" in out and "10.00" in out
