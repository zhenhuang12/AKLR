# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's low-ratio indexer on decode and target verify (low_ratio_index_topk_hip_decode, sglang 1.0.0)
on a stand-in backend and module: the op is asked on empty stand-ins before sglang prepares the query, then scores
and selects into the ratio's page indices; the raw-index buffer, which a decode or verify step never reads, is
left as it is. Identity rows, a two-level layer whose context passes the candidate span and a workspace other than
the row-group one stay on sglang; where the op declines after the preparation, sglang's logits and top-k run on the
inputs already prepared."""

import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer import api
from tests.plugins.sglang.cases import SMALL_POINTS

LOW = "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip"
TARGET = f"{LOW}.low_ratio_index_topk_hip_decode"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
CONTRACT_ID = "dsv4_low_ratio_indexer_decode_topk@1.0"

# a verify step of 8 requests of 6 rows (the capture's 48 x 6 shrunk), 32 index heads, 512 selected
REQUESTS, ROWS_PER_REQUEST, HEADS, TOPK, PAGES, COLUMNS = 8, 6, 32, 512, 40, 12
ROWS = REQUESTS * ROWS_PER_REQUEST


def low_ratio_index_topk_hip_decode(backend, layer, x, q_lora, pos, forward_batch):
    """sglang 1.0.0's signature."""


class RowgroupWorkspace(NamedTuple):
    """FP4RowgroupDecodeWorkspace."""

    guarded_page_table: torch.Tensor
    max_seq_len: int
    query_start_loc: torch.Tensor
    rows_per_seq: int


class ScheduleWorkspace(NamedTuple):
    """FP4DecodeWorkspace, the schedule kernel's."""

    guarded_page_table: torch.Tensor
    max_seq_len: int


class Low(ModuleType):
    """low_ratio_backend_hip as the route reads it: its kernels record their calls, in order with the op's."""

    LOW_RATIO_PAGE_TABLE_BUCKET = 64
    FP4RowgroupDecodeWorkspace = RowgroupWorkspace

    def __init__(self, events):
        super().__init__(LOW)
        self.events = events
        self.identity = False
        self.fits_span = True
        self.logits_calls, self.topk_calls = [], []

    def low_ratio_decode_rows_are_identity(self, backend, forward_batch, ratio):
        return self.identity

    def low_ratio_decode_rows_fit_candidate_span(self, backend, forward_batch):
        return self.fits_span

    def _indexer_inputs(self, layer, x, q_lora, pos):
        self.events.append("prepare")
        rows = x.shape[0]
        return (
            torch.ones(rows, HEADS, 64, dtype=torch.int8),
            torch.ones(rows, 1, 4, 16, 4, dtype=torch.uint8),
            torch.ones(rows, HEADS, dtype=torch.bfloat16),
        )

    def rowgroup_table_columns(self, max_context_len, ratio, page_table_bucket=4):
        return COLUMNS

    def aiter_fp4_paged_mqa_logits(self, **kwargs):
        self.events.append("sglang logits")
        self.logits_calls.append(kwargs)
        return torch.zeros(kwargs["q_fp4"].shape[0], (COLUMNS - 4) * 64)

    def topk_transform_paged_hip(self, scores, seq_lens, page_table, page_indices, page_size, raw_indices):
        self.events.append("sglang top-k")
        self.topk_calls.append((scores, seq_lens, page_table, page_indices, page_size, raw_indices))
        page_indices.fill_(7)


class Op:
    """The op's api: records each question and call; declines with ``declines`` (asked) or ``fails`` (called)."""

    def __init__(self, events, declines=None, fails=None):
        self.events, self.declines, self.fails = events, declines, fails
        self.asked, self.calls = [], []

    def fallback_reason(self, **kwargs):
        self.events.append("asked")
        self.asked.append(kwargs)
        return self.declines

    def __call__(self, **kwargs):
        self.events.append("op")
        self.calls.append(kwargs)
        if self.fails is not None:
            return self.fails
        kwargs["out"].fill_(5)
        return kwargs["out"]


class Mode:
    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "decode"

    def is_target_verify(self):
        return self.name == "target_verify"


def backend(*, ratio=1, page8=False, workspace="rowgroup", rows=ROWS, rows_per_seq=ROWS_PER_REQUEST):
    """DeepseekV4HipRadixBackend as low_ratio_index_topk_hip_decode reads it: a verify capture's metadata, the
    raw-index buffer allocated (sglang allocates it for ratios 1 and 2 on every step)."""
    guarded = torch.zeros(rows, COLUMNS, dtype=torch.int32)
    if workspace == "rowgroup":
        workspaces = {
            ratio: RowgroupWorkspace(
                guarded,
                (COLUMNS - 4) * 64,
                torch.arange(0, rows + 1, rows_per_seq, dtype=torch.int32),
                rows_per_seq,
            )
        }
    elif workspace == "schedule":
        workspaces = {ratio: ScheduleWorkspace(guarded, (COLUMNS - 4) * 64)}
    else:
        workspaces = {}
    page_indices = torch.full((rows, TOPK), -1, dtype=torch.int32)
    raw_indices = torch.full((rows, TOPK), -1, dtype=torch.int32)
    indexer_metadata = SimpleNamespace(
        page_table=torch.zeros(rows, COLUMNS - 4, dtype=torch.int32),
        compressed_seq_lens=torch.full((rows,), 100, dtype=torch.int32),
        compressed_page_size=64,
    )
    core = SimpleNamespace(
        sparse_page_indices=lambda r: page_indices if r == ratio else None,
        sparse_raw_indices=lambda r: raw_indices if r == ratio else None,
    )
    metadata = SimpleNamespace(
        core_metadata=core,
        low_ratio_indexer_metadata=lambda r: indexer_metadata if r == ratio else None,
        fp4_low_ratio_decode_workspaces=workspaces,
    )
    payload = torch.zeros(PAGES, 1, 4, 64, 16, dtype=torch.uint8)
    scale = torch.zeros(PAGES, 1, 4, 64, dtype=torch.uint8)
    pool = SimpleNamespace(
        get_index_k_fp4_payload_buffer=lambda layer_id: payload,
        get_index_k_fp4_scale_buffer=lambda layer_id: scale,
        low_ratio_index_k_page8=lambda layer_id: page8,
    )
    return SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata=metadata,
        candidate_masks="published",
        max_context_len=(COLUMNS - 8) * 64,
        page_indices=page_indices,
        raw_indices=raw_indices,
        indexer_metadata=indexer_metadata,
        payload=payload,
        scale=scale,
        guarded=guarded,
    )


def layer(*, ratio=1, source=False, consumer=False):
    return SimpleNamespace(
        layer_id=3,
        compress_ratio=ratio,
        indexer=SimpleNamespace(
            is_candidate_source=source, uses_candidates=consumer, n_heads=HEADS, n_local_heads=HEADS
        ),
    )


def call(be, lay, *, mode="target_verify", rows=ROWS):
    x = torch.zeros(rows, 16, dtype=torch.bfloat16)
    return ROUTE(
        be,
        lay,
        x,
        torch.zeros(rows, 8),
        torch.zeros(rows, dtype=torch.int64),
        SimpleNamespace(forward_mode=Mode(mode)),
    )


@pytest.fixture
def events():
    return []


@pytest.fixture
def low(monkeypatch, events):
    module = Low(events)
    monkeypatch.setitem(sys.modules, LOW, module)
    return module


@pytest.fixture
def op(monkeypatch, events):
    recorded = Op(events)
    monkeypatch.setattr(api, "dsv4_low_ratio_indexer_decode_topk", recorded)
    return recorded


def test_the_route_takes_sglangs_function_with_its_parameters():
    assert "1.0.0" in DECLARED.versions and not DECLARED.around
    assert (
        inspect.signature(ROUTE).parameters.keys()
        == inspect.signature(low_ratio_index_topk_hip_decode).parameters.keys()
    )


@pytest.mark.parametrize("mode", ["target_verify", "decode"])
def test_a_verify_step_is_asked_before_the_query_is_prepared_and_then_served(low, op, events, mode):
    be, lay = backend(), layer()
    assert call(be, lay, mode=mode) is None
    assert events == ["asked", "prepare", "op"]
    (asked,), (called,) = op.asked, op.calls
    # the question's query is an empty stand-in of the prepared one's shape and dtype
    assert asked["q_fp4"].shape == (ROWS, HEADS, 64) and asked["q_fp4"].dtype == torch.uint8
    assert asked["q_scale"].shape == (ROWS, 1, 4, 16, 4) and asked["weights"].shape == (ROWS, HEADS)
    for name in ("k_payload", "k_scale", "page_table", "seq_lens", "out", "rows_per_request", "page8"):
        assert asked[name] is called[name] or asked[name] == called[name]
    # sglang's int8 query reaches the op as its bytes
    assert called["q_fp4"].dtype == torch.uint8 and called["q_fp4"].shape == (ROWS, HEADS, 64)
    assert called["k_payload"] is be.payload and called["k_scale"] is be.scale
    # the row-group workspace's guarded table, the rows' compressed lengths, its rows a request
    assert called["page_table"] is be.guarded
    assert called["seq_lens"] is be.indexer_metadata.compressed_seq_lens
    assert called["rows_per_request"] == ROWS_PER_REQUEST and called["page8"] is False
    assert called["out"] is be.page_indices and bool((be.page_indices == 5).all())
    # nothing of sglang's scoring runs; the raw indices, read by prefill only, stay as they were
    assert not low.logits_calls and not low.topk_calls
    assert bool((be.raw_indices == -1).all())


def test_a_page8_pool_is_passed_as_such(low, op):
    assert call(backend(page8=True), layer()) is None
    assert op.calls[0]["page8"] is True


def test_rows_scoring_on_their_own_take_one_row_a_request(low, op):
    assert call(backend(rows_per_seq=1), layer()) is None
    assert op.calls[0]["rows_per_request"] == 1


def test_a_candidate_source_within_the_span_publishes_no_candidates(low, op):
    be = backend()
    assert call(be, layer(source=True)) is None
    assert be.candidate_masks is None and len(op.calls) == 1


def test_a_candidate_consumer_within_the_span_runs_the_plain_top_k(low, op):
    be = backend()
    assert call(be, layer(consumer=True)) is None
    assert be.candidate_masks == "published" and len(op.calls) == 1


@pytest.mark.parametrize("flags", [{"source": True}, {"consumer": True}])
def test_a_two_level_layer_past_the_candidate_span_stays_on_sglang(low, op, events, flags):
    low.fits_span = False
    be = backend()
    assert call(be, layer(**flags)) is FallbackReason.OUT_OF_CONTRACT
    assert events == [] and be.candidate_masks == "published"


def test_identity_rows_stay_on_sglang(low, op, events):
    low.identity = True
    assert call(backend(), layer()) is FallbackReason.OUT_OF_CONTRACT
    assert events == []


@pytest.mark.parametrize(
    "be",
    [
        pytest.param(lambda: backend(workspace="schedule"), id="schedule-workspace"),
        pytest.param(lambda: backend(workspace=None), id="no-workspace"),
        pytest.param(lambda: backend(rows=ROWS + 6), id="stale-workspace"),
    ],
)
def test_a_call_off_the_row_group_workspace_stays_on_sglang(low, op, events, be):
    assert call(be(), layer()) is FallbackReason.OUT_OF_CONTRACT
    assert events == []


def test_another_forward_mode_stays_on_sglang(low, op, events):
    assert call(backend(), layer(), mode="extend") is FallbackReason.OUT_OF_CONTRACT
    assert events == []


def test_a_decline_before_the_preparation_costs_no_launch(low, monkeypatch, events):
    declining = Op(events, declines=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "dsv4_low_ratio_indexer_decode_topk", declining)
    assert call(backend(), layer()) is FallbackReason.NO_SCHEMA
    assert events == ["asked"]


def test_a_decline_after_the_preparation_runs_sglangs_scoring_on_it(low, monkeypatch, events):
    failing = Op(events, fails=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "dsv4_low_ratio_indexer_decode_topk", failing)
    be = backend(page8=True)
    assert call(be, layer()) is None
    assert events == ["asked", "prepare", "op", "sglang logits", "sglang top-k"]
    (logits,) = low.logits_calls
    assert logits["is_decode"] is True and logits["page8"] is True and logits["weight_scale"] == 1.0
    assert logits["decode_workspace"] is be.forward_metadata.fp4_low_ratio_decode_workspaces[1]
    assert logits["page_table"] is be.indexer_metadata.page_table
    assert logits["rowgroup_table_columns"] == COLUMNS and logits["page_table_bucket"] == 64
    ((_, seq_lens, page_table, page_indices, page_size, raw_indices),) = low.topk_calls
    assert (
        seq_lens is be.indexer_metadata.compressed_seq_lens and page_table is be.indexer_metadata.page_table
    )
    assert page_indices is be.page_indices and page_size == 64 and raw_indices is be.raw_indices


def test_the_op_has_a_small_point_inside_its_domain():
    contract = ContractRegistry.default().get(CONTRACT_ID)
    points = [p for p in SMALL_POINTS if p.contract_id == CONTRACT_ID]
    assert points
    for point in points:
        contract.check_point(point)
        assert contract.domain.contains(point)
    # the ratio's page indices: sglang's buffer, written in place
    assert contract.required_outputs == ("out",)
