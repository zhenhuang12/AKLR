# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, SkewedRowsDistribution


def _table(shape, seed=0, decay=80.0):
    distribution = SkewedRowsDistribution(lo=0, hi=383, decay=decay)
    return distribution, distribution.sample(shape, DType.INT32, torch.Generator().manual_seed(seed))


def test_skewed_rows_are_distinct_and_in_range():
    distribution, table = _table((288, 7))
    assert tuple(table.shape) == (288, 7)
    assert table.dtype == torch.int32
    assert distribution.contains(table, DType.INT32)
    assert all(row.unique().numel() == 7 for row in table)
    assert torch.equal(table, _table((288, 7))[1])


def test_skewed_rows_have_few_hot_values_and_a_long_tail():
    """The picks of DeepSeek-V4.1-Flash's decode: 176, 42, 9 and 3 at k = 1, 10, 40 and 80, 155 experts."""
    counts = torch.stack(
        [_table((288, 7), seed)[1][:, :6].flatten().long().bincount(minlength=384) for seed in range(16)]
    )
    ranked = counts.sort(dim=1, descending=True).values.double().mean(dim=0)
    for k, picks in ((1, 176), (10, 42), (40, 8.6), (80, 3)):
        assert ranked[k - 1] == pytest.approx(picks, rel=0.15)
    assert (counts > 0).sum(dim=1).double().mean() == pytest.approx(155, rel=0.05)


def test_skewed_rows_heat_other_values_for_another_seed():
    hottest = {int(_table((288, 7), seed)[1].flatten().long().bincount().argmax()) for seed in range(8)}
    assert len(hottest) > 4


def test_skewed_rows_reject_out_of_range():
    distribution, table = _table((4, 7))
    table[1, 2] = 384
    assert not distribution.contains(table, DType.INT32)


def test_skewed_rows_need_enough_values():
    with pytest.raises(ValueError, match="distinct"):
        SkewedRowsDistribution(lo=0, hi=5).sample((4, 7), DType.INT32, torch.Generator())
