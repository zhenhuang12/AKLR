"""A parameter the sampled tensors do not show has the value a call that leaves it out gives it.

AKLR tells some layouts by an argument (operand_format, storage, ...). Asked with None, such a contract refused
tensors it takes.
"""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path[:0] = [str(HERE.parent), str(ROOT)]
import contracts_table  # noqa: E402

FP8, F32 = "float8_e4m3fn", "float"
CONTRACT = "gemm_a8w8_blockwise_scaled@1.0"


def sampled(a, b, a_scale, b_scale):
    shapes = ((a, FP8), (b, FP8), (a_scale, F32), (b_scale, F32))
    return [{"dims": list(dims), "dtype": dtype} for dims, dtype in shapes]


FITS = sampled((32, 4096), (8192, 4096), (32, 32), (64, 32))
# the weight's columns are not the activation's
DOES_NOT = sampled((32, 4096), (8192, 2048), (32, 32), (64, 32))


@pytest.fixture(scope="module")
def said():
    requests = [json.dumps([x, []]) for x in (FITS, DOES_NOT)]
    answers = contracts_table.ask(ROOT, requests, workers=1)
    return [answers[r] for r in requests]


def names(answer, kind):
    return [x["contract"] for x in answer[kind]]


def test_a_contract_told_its_layout_by_an_argument_takes_the_tensors(said):
    assert CONTRACT in names(said[0], "accepted") and CONTRACT not in names(said[0], "refused")


def test_tensors_that_do_not_fit_are_still_refused(said):
    assert CONTRACT not in names(said[1], "accepted")


@pytest.fixture()
def held():
    find = str(contracts_table.FIND)
    sys.path.append(find)
    try:
        import aklr_bind

        from aklr.core.contract.registry import ContractRegistry

        (contract,) = [c for c in ContractRegistry.default().contracts() if c.contract_id == CONTRACT]
        yield aklr_bind, aklr_bind.Contract(contract)
    finally:
        sys.path.remove(find)


def given(aklr_bind, sample):
    out = []
    for at, a in enumerate(sample):
        dtype = aklr_bind.torch_dtype(a["dtype"])
        forms = aklr_bind.forms_of(a["dims"], None)
        out.append({"at": at, "dims": a["dims"], "dtype": dtype, "forms": forms, "spare": False})
    return out


def test_the_default_layout_is_the_one_asked_first(held):
    aklr_bind, contract = held
    assert contract.named_layouts == {"operand_format": ["none:none", "none:preshuffled"]}
    found, cut = contract.bindings(given(aklr_bind, FITS), aklr_bind.Stand())
    assert found and not cut and all("operand_format" not in not_seen for *_, not_seen in found)
    found, _ = contract.bindings(given(aklr_bind, FITS), aklr_bind.Stand(), True)
    # every value is then asked: the other layout is found too, after the default's
    said = [not_seen["operand_format"]["value"] for *_, not_seen in found]
    assert said[0] == "none:none" and set(said) == {"none:none", "none:preshuffled"}


def test_a_layout_only_the_argument_makes_is_said_to_be_unseen(held):
    aklr_bind, contract = held
    real = contract.marked_key
    contract.marked_key = lambda call, marks: (
        real(call, marks) if call["operand_format"] == "none:preshuffled" else None
    )
    for every_value in (False, True):
        found, _ = contract.bindings(given(aklr_bind, FITS), aklr_bind.Stand(), every_value)
        assert found
        assert {not_seen["operand_format"]["value"] for *_, not_seen in found} == {"none:preshuffled"}
