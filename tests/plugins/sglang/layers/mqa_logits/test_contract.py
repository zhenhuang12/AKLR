# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""fp8_mqa_logits on the windows a real prefill gives it, not the full window its inputs draw."""

import torch

from aklr.core.contract import semantics
from tests.op_case import OpCase


def test_ragged_windows_write_inside_each_rows_window_only() -> None:
    """Two requests back to back, 5 rows over keys [0, 100) and 3 over [100, 300), each row's
    window causal within its request, one row's empty: the reference rewrites the logits inside
    a row's window and keeps every other one, and the windows lie in the inputs' distributions."""
    case = OpCase.of("fp8_mqa_logits@1.0")
    inputs = case.inputs()
    starts = torch.tensor([0, 0, 0, 0, 0, 100, 100, 100], dtype=torch.int32)
    ends = torch.tensor([20, 40, 60, 80, 100, 100, 200, 300], dtype=torch.int32)
    distributions = case.schema().distributions_at(case.point)
    assert semantics.contains(distributions["cu_starts"], starts, "int32")
    assert semantics.contains(distributions["cu_ends"], ends, "int32")
    assert inputs["cu_starts"].tolist() == [0] * 8 and inputs["cu_ends"].tolist() == [300] * 8
    before = inputs["logits"].clone()
    full = case.contract.reference.reference(**inputs)["logits"]
    ragged = case.contract.reference.reference(**{**inputs, "cu_starts": starts, "cu_ends": ends})["logits"]
    columns = torch.arange(before.shape[1])
    inside = (columns >= starts[:, None]) & (columns < ends[:, None])
    assert inside[5].sum() == 0 and inside[7, 100:300].all() and not inside[7, :100].any()
    assert torch.equal(ragged[~inside], before[~inside])
    assert torch.equal(ragged[inside], full[inside])
    assert not torch.equal(full[inside], before[inside])
