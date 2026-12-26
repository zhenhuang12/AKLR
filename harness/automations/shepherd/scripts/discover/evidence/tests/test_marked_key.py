"""A layout variant's mark that is the tensor's own property (ndim) is compared, never written."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "aklr_contract_binder", Path(__file__).resolve().parents[1] / "aklr_bind.py"
)
binder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binder)


@pytest.fixture
def marked_key():
    held = SimpleNamespace(key_of=lambda call: "key")
    return lambda call, marks: binder.Contract.marked_key(held, call, marks)


def test_a_rank_the_tensor_has_is_taken_and_another_is_not(marked_key):
    call = {name: torch.empty(2, 3, 4, device="meta") for name in ("w1", "w1_scale")}
    marks = {"w1.is_shuffled": True, "w1_scale.ndim": 3}
    assert marked_key(call, marks) == "key"
    assert marked_key(call, marks | {"w1_scale.ndim": 2}) is None
    assert not hasattr(call["w1"], "is_shuffled") and call["w1_scale"].ndim == 3


def test_a_mark_on_a_tensor_the_call_has_not_takes_nothing(marked_key):
    assert marked_key({"w1": torch.empty(2, device="meta")}, {"w1_scale.ndim": 1}) is None
