# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import math
from pathlib import Path

import pytest
import torch

from aklr.core.contract import semantics
from tests.op_case import OpCase


class TestRowMajorInputs:
    """``row_major_inputs``: seeded by the workload and the input set alone."""

    def test_same_input_set_draws_same_values(self) -> None:
        """Drawn twice for the fused_moe case's ``numeric/0``, every tensor is bitwise equal."""
        case = OpCase.of("fused_moe@1.0")
        first, second = case.inputs("numeric/0"), case.inputs("numeric/0")
        assert first.keys() == second.keys()
        for name, value in first.items():
            if torch.is_tensor(value):
                assert torch.equal(
                    value.contiguous().view(torch.uint8),
                    second[name].contiguous().view(torch.uint8),
                ), name

    def test_other_input_set_draws_other_values(self) -> None:
        """``numeric/0`` and ``numeric/1`` of the gemm case differ in some tensor."""
        case = OpCase.of("gemm@1.0")
        first, second = case.inputs("numeric/0"), case.inputs("numeric/1")
        assert any(
            not torch.equal(value, second[name]) for name, value in first.items() if torch.is_tensor(value)
        )


class TestPoolDistributions:
    """The multi-GB pools: drawn in their distribution, no two pages alike."""

    def test_kv_cache_pages_all_differ(self) -> None:
        """A dsv4 fp8 pool longer than its tiled payload pages: every page, the one a
        tile period away included, differs from every other, and all are normal."""
        distribution = semantics.Deepseekv4Fp8KvCacheDistribution()
        generator = torch.Generator().manual_seed(0)
        pool = distribution.sample((600, 4, 1, 584), "uint8", generator)
        assert distribution.contains(pool, "uint8")
        pages = pool.reshape(600, -1)
        assert len(torch.unique(pages, dim=0)) == 600

    def test_byte_pool_covers_its_range(self) -> None:
        """A uint8 int_range 0..63 pool takes every value in range and none outside."""
        distribution = semantics.IntRangeDistribution(lo=0, hi=63)
        pool = distribution.sample((1000, 132), "uint8", torch.Generator())
        assert pool.dtype == torch.uint8
        assert torch.equal(pool.unique(), torch.arange(64, dtype=torch.uint8))

    def test_distinct_values_differ_within_a_row(self) -> None:
        """Distinct int_range rows shorter than the range: in range, no value twice."""
        distribution = semantics.IntRangeDistribution(lo=3, hi=202, distinct=True)
        values = distribution.sample((64, 100), "int32", torch.Generator().manual_seed(0))
        assert values.shape == (64, 100) and values.dtype == torch.int32
        assert distribution.contains(values, "int32")


_EXACT = semantics.ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_SQNR = semantics.SqnrBound(min_sqnr_db=13.0)


class TestErrorBounds:
    """The elementwise bounds, integers included."""

    def test_integral_off_by_one_fails(self) -> None:
        """An integer output under a zero tolerance must be exact."""
        y = torch.arange(16, dtype=torch.int32)
        actual = y.clone()
        actual[0] += 1
        is_passed, detail = _EXACT.compare(actual, y)
        assert not is_passed and "peak_bound_multiple inf," in detail

    def test_integral_compares_exactly_past_float32(self) -> None:
        """Ids past 2**24, one off: float32 would hold both as one value; compare must not."""
        y = torch.full((16,), 2**30 + 1, dtype=torch.int32)
        actual = y.clone()
        actual[0] -= 1
        is_passed, detail = _EXACT.compare(actual, y)
        assert not is_passed and detail.startswith("violation_fraction 0.0625,")

    def test_an_empty_output_passes(self) -> None:
        """An output with no element is within any bound."""
        assert _EXACT.compare(torch.zeros(0), torch.zeros(0))[0]
        assert _SQNR.compare(torch.zeros(0), torch.zeros(0))[0]

    def test_two_elements_past_the_bound_fail(self) -> None:
        """2 of 2000 elements past B: the output fails, its violation_fraction exactly 1e-3, which a
        float32 mean would miss."""
        y = torch.zeros(2000)
        actual = y.clone()
        actual[:2] = 1.0
        bound = semantics.ToleranceBound(absolute_tolerance=0.5, relative_tolerance=0)
        is_passed, detail = bound.compare(actual, y)
        assert not is_passed and detail.startswith("violation_fraction 0.001,")


class TestSqnrBound:
    """``sqnr``: the whole output passes at an SQNR of at least ``min_sqnr_db``."""

    @pytest.mark.parametrize(("noise_db", "is_passed"), [(None, True), (20.0, True), (6.0, False)])
    def test_passes_at_threshold(self, noise_db: float | None, is_passed: bool) -> None:
        """The reference rounded to bf16 and ~20 dB of biased noise pass; ~6 dB fails."""
        y = torch.randn(64, 128, generator=torch.manual_seed(0))
        actual = y if noise_db is None else y + y.norm() / y.numel() ** 0.5 * 10 ** (-noise_db / 20)
        assert _SQNR.compare(actual.bfloat16(), y)[0] is is_passed

    def test_noise_past_float32_keeps_its_sqnr(self) -> None:
        """4096 values of 2**127, one turned to -2**127: the difference 2**128 is past float32's
        range, the SQNR about 30 dB."""
        y = torch.full((4096,), 2.0**127)
        actual = y.bfloat16()
        actual[0] = -(2.0**127)
        assert _SQNR.compare(actual, y)[0]

    def test_large_values_keep_their_sqnr(self) -> None:
        """Values near 2**100, whose squares are past float32's range: an offset of 2**-10 of
        the peak passes (about 47 dB), one of the peak fails (below 0 dB)."""
        y = torch.randn(64, 128, generator=torch.manual_seed(0)) * 2.0**100
        peak = y.abs().max()
        for offset, is_passed in ((peak * 2.0**-10, True), (peak, False)):
            assert _SQNR.compare((y + offset).bfloat16(), y)[0] is is_passed

    @pytest.mark.parametrize(
        ("reference", "fault", "n_nonfinite"),
        [
            pytest.param(1.0, math.nan, 1, id="nan"),
            pytest.param(0.0, 1.0, 0, id="zero_reference"),
        ],
    )
    def test_fails_fault(self, reference: float, fault: float, n_nonfinite: int) -> None:
        """One NaN fails as a non-finite mismatch; any noise on an all-zero reference
        fails."""
        y = torch.full((8, 8), reference)
        actual = y.bfloat16()
        actual[0, 0] = fault
        is_passed, detail = _SQNR.compare(actual, y)
        assert not is_passed and detail.endswith(f" {n_nonfinite} non-finite mismatches")


class TestRoundedToBfloat16:
    """``rounded_to_bfloat16``: torch's own float32 to bfloat16 cast, rounded once."""

    def test_float32_values_round_as_torch_casts_them(self) -> None:
        """Random float32 bit patterns, every exponent included: the helper's bfloat16 is the
        cast's, subnormals, overflow to infinity and NaN alike."""
        bits = torch.randint(-(2**31), 2**31, (1 << 20,), generator=torch.Generator().manual_seed(0))
        edges = torch.tensor([0.0, -0.0, 2.0**-133, 2.0**-134, 2.0**-149, 3.3961e38, -3.3961e38, math.inf])
        x = torch.cat((bits.int().view(torch.float32), edges))
        expected = x.bfloat16().float()
        torch.testing.assert_close(semantics.rounded_to_bfloat16(x), expected, rtol=0, atol=0, equal_nan=True)


class TestScaleLayouts:
    """The byte that the e8m0 scale layouts write into their padding."""

    @staticmethod
    def _stored_bytes(layout: semantics.Layout, shape: tuple[int, ...], fill: int) -> torch.Tensor:
        """``layout``'s stored bytes of row-major e8m0 scales that are all ``fill``."""
        scales = torch.full(shape, fill, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return layout.encode(scales).view(torch.uint8)

    @pytest.mark.parametrize(
        ("layout", "shape", "pad"),
        [
            # gemm_a4w4_mxfp4's b_shuffled a_scale at m = 33, k = 2880: rows and groups padded
            (semantics.E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True), (33, 90), 0x00),
            (semantics.E8M0Scales(block_size=32, pad_to=(32, 8), shuffled=True), (2, 40, 12), 0x00),
            (semantics.E8M0Scales(block_size=32, pad_to=(1, 8)), (3, 12), 0x00),
            # fused_moe's w1_scale and w2_scale at inter_dim 384, 12 groups padded to 16: 1.0, as
            # aiter's shuffle_scale(is_guinterleave=True) pads the scales sglang serves
            (semantics.GateUpInterleavedScales(gate_up=True), (2, 64, 12), 0x7F),
            (semantics.GateUpInterleavedScales(gate_up=False), (2, 64, 12), 0x7F),
        ],
    )
    def test_padding_value(self, layout: semantics.Layout, shape: tuple[int, ...], pad: int) -> None:
        """Every byte the layout pads is ``pad``: of the bytes stored from scales all 1 and all
        2, the ones both share, as many as the stored shape adds."""
        ones, twos = self._stored_bytes(layout, shape, 1), self._stored_bytes(layout, shape, 2)
        padding = ones == twos
        assert padding.sum().item() == math.prod(layout.storage_shape(shape)) - math.prod(shape)
        assert (ones[padding] == pad).all()


class TestRuns:
    """``encode_runs`` and ``decode_runs``: an integer tensor's values as arithmetic runs and
    repeats of them."""

    @pytest.mark.parametrize(
        ("values", "runs"),
        [
            ([], []),
            ([7], [[7, 0, 1]]),
            ([5, 5, 5, 5], [[5, 0, 4]]),
            ([3, 4, 5, 6], [[3, 1, 4]]),
            ([0, 0, 0, 9, 9, 9], [[0, 0, 3], [9, 0, 3]]),
            ([1, 2, 3, 1, 2, 3, 4], [[1, 1, 3], [1, 1, 4]]),
            ([10, 8, 6, 0], [[10, -2, 3], [0, 0, 1]]),
            ([4, 9], [[4, 5, 2]]),
        ],
        ids=["empty", "one", "constant", "ramp", "blocks", "ramps", "down_then_one", "pair"],
    )
    def test_values_round_trip_through_the_fewest_greedy_runs(
        self, values: list[int], runs: list[list[int]]
    ) -> None:
        tensor = torch.tensor(values, dtype=torch.int32)
        assert semantics.encode_runs(tensor) == runs
        assert semantics.decode_runs(runs).tolist() == values

    def test_random_values_round_trip(self) -> None:
        """Values that need a run every element or two still decode to themselves, in int64."""
        tensor = torch.randint(-50, 50, (4, 100), generator=torch.Generator().manual_seed(0))
        runs = semantics.encode_runs(tensor)
        decoded = semantics.decode_runs(runs)
        assert decoded.dtype == torch.int64
        assert torch.equal(decoded, tensor.reshape(-1))

    def test_too_many_runs_fold_into_repeats(self) -> None:
        """1024 runs are written as they are. One more folds: a staircase is one repeat, as are
        the key windows of a prefill over pooled keys, which end one key later every few rows."""
        blocks = torch.arange(1024).repeat_interleave(3) * 7
        assert len(semantics.encode_runs(blocks)) == 1024
        stairs = torch.arange(1025).repeat_interleave(3) * 7
        assert semantics.encode_runs(stairs) == [[0, 0, 3, 1025, 7]]
        assert torch.equal(semantics.decode_runs([[0, 0, 3, 1025, 7]]), stairs)
        # two requests back to back, each a short first stair and then whole ones: a few runs
        # around one repeat a request
        ends = torch.cat([(torch.arange(8192) + 3) // 4 + offset for offset in (500, 9000)])
        runs = semantics.encode_runs(ends)
        assert len(runs) <= 8
        assert sorted(run[3] for run in runs if len(run) == 5) == [2046, 2046]
        assert semantics.n_run_values(runs) == 16384
        assert torch.equal(semantics.decode_runs(runs), ends)

    def test_values_no_repeat_holds_are_not_encoded(self) -> None:
        """What neither runs nor repeats hold in ``max_runs`` is ``None``, and so is what would
        take more plain runs than are worth folding."""
        generator = torch.Generator().manual_seed(0)
        assert semantics.encode_runs(torch.randint(0, 8192, (4096,), generator=generator)) is None
        assert semantics.encode_runs(torch.tensor([0, 5, 0, 7, 1, 9, 2]), max_runs=2) is None
        assert semantics.encode_runs(torch.tensor([0, 5, 0, 5, 1]), max_runs=2) == [
            [0, 5, 2, 2, 0],
            [1, 0, 1],
        ]
        assert semantics.encode_runs(torch.randint(0, 9, (200_000,), generator=generator)) is None


class TestIntRangeDraw:
    """``IntRangeDistribution.draw``: the support stays [lo, hi], the draw is one end of it."""

    @pytest.mark.parametrize(("draw", "value"), [("lo", 3), ("hi", 9)])
    def test_draws_the_end_of_the_range(self, draw: str, value: int) -> None:
        distribution = semantics.IntRangeDistribution(lo=3, hi=9, draw=draw)
        sample = distribution.sample((5,), "int32", torch.Generator())
        assert sample.dtype == torch.int32
        assert sample.tolist() == [value] * 5
        assert distribution.contains(torch.tensor([3, 6, 9]), "int32")
        assert not distribution.contains(torch.tensor([10]), "int32")

    def test_the_default_draw_is_left_out_of_the_json(self) -> None:
        assert "draw" not in semantics.IntRangeDistribution(lo=0, hi=1).model_dump(mode="json")
        assert semantics.IntRangeDistribution(lo=0, hi=1, draw="hi").model_dump(mode="json")["draw"] == "hi"

    def test_distinct_values_are_drawn_uniformly(self) -> None:
        with pytest.raises(ValueError, match="distinct values are drawn uniformly"):
            semantics.IntRangeDistribution(lo=0, hi=9, distinct=True, draw="lo")


class TestTracedInputs:
    """``row_major_inputs`` of a workload with ``values``: those tensors are the recorded ones."""

    def test_a_tensor_named_in_values_is_its_runs(self) -> None:
        """The mqa case's windows from their runs, int32 and in shape; every other input as drawn
        without them."""
        case = OpCase.of("fp8_mqa_logits@1.0")
        schema = case.schema()
        schema_json = schema.model_dump(mode="json")
        workload = schema_json["workloads"][0]
        starts = [[0, 0, 5], [100, 0, 3]]
        ends = [[1, 1, 5], [100, 0, 1], [102, 99, 2]]
        traced = {**workload, "values": {"cu_starts": starts, "cu_ends": ends}}
        distributions = schema.distributions_at(case.point)

        def draw(w: dict) -> dict:
            return semantics.row_major_inputs(
                schema_json, w, distributions, input_set="trial 0", device="cpu"
            )

        plain, inputs = draw(workload), draw(traced)
        assert inputs["cu_starts"].dtype == torch.int32
        assert inputs["cu_starts"].tolist() == [0, 0, 0, 0, 0, 100, 100, 100]
        assert inputs["cu_ends"].tolist() == [1, 2, 3, 4, 5, 100, 102, 201]
        assert list(inputs) == list(plain)
        for name in plain.keys() - {"cu_starts", "cu_ends"}:
            assert torch.equal(
                inputs[name].contiguous().view(torch.uint8), plain[name].contiguous().view(torch.uint8)
            ), name
        assert semantics.workload_hash(schema.name, traced) == semantics.workload_hash(schema.name, workload)


class TestWholeValues:
    """``row_major_inputs`` of a workload whose ``values`` name a file: that tensor is the file's."""

    @staticmethod
    def _traced(tmp_path: Path) -> tuple[OpCase, dict, dict, torch.Tensor]:
        """The sparse MLA prefill case with its top-k slots in a file under ``tmp_path``."""
        case = OpCase.of("dsa_sparse_mla_prefill@1.0")
        schema_json = case.schema().model_dump(mode="json")
        workload = schema_json["workloads"][0]
        slots = torch.randint(-1, 512, (96, 64), generator=torch.Generator().manual_seed(0)).int()
        data = slots.numpy().tobytes()
        sha256 = hashlib.sha256(data).hexdigest()
        (tmp_path / f"{sha256}.bin").write_bytes(data)
        raw = {"sha256": sha256, "dtype": "int32", "shape": [96, 64]}
        return case, schema_json, {**workload, "values": {"topk_indices": raw}}, slots

    @staticmethod
    def _draw(case: OpCase, schema_json: dict, workload: dict, input_set: str = "trial 0") -> dict:
        distributions = case.schema().distributions_at(case.point)
        return semantics.row_major_inputs(
            schema_json, workload, distributions, input_set=input_set, device="cpu"
        )

    def test_a_tensor_named_by_a_file_is_the_files_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case, schema_json, traced, slots = self._traced(tmp_path)
        monkeypatch.setenv("AKLR_VALUES_DIR", str(tmp_path))
        first, second = (
            self._draw(case, schema_json, traced),
            self._draw(case, schema_json, traced, "trial 1"),
        )
        assert first["topk_indices"].dtype == torch.int32
        assert torch.equal(first["topk_indices"], slots)
        assert torch.equal(second["topk_indices"], slots)
        plain = self._draw(case, schema_json, {k: v for k, v in traced.items() if k != "values"})
        assert not torch.equal(plain["topk_indices"], slots)
        assert torch.equal(first["q"].view(torch.uint8), plain["q"].view(torch.uint8))

    def test_a_missing_or_altered_file_is_an_error_where_the_directory_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case, schema_json, traced, _ = self._traced(tmp_path)
        (file,) = tmp_path.iterdir()
        monkeypatch.setenv("AKLR_VALUES_DIR", str(tmp_path / "elsewhere"))
        with pytest.raises(ValueError, match=f"topk_indices: .*{file.name}"):
            self._draw(case, schema_json, traced)
        monkeypatch.setenv("AKLR_VALUES_DIR", str(tmp_path))
        file.write_bytes(bytes(len(file.read_bytes())))
        with pytest.raises(ValueError, match="topk_indices: .*sha256"):
            self._draw(case, schema_json, traced)

    def test_without_the_directory_the_tensor_is_drawn_and_a_warning_says_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A machine without the recorded files (CI) measures on the contract's distribution, and says it."""
        case, schema_json, traced, slots = self._traced(tmp_path)
        monkeypatch.delenv("AKLR_VALUES_DIR", raising=False)
        with caplog.at_level("WARNING"):
            drawn = self._draw(case, schema_json, traced)
        plain = self._draw(case, schema_json, {k: v for k, v in traced.items() if k != "values"})
        assert torch.equal(drawn["topk_indices"], plain["topk_indices"])
        assert not torch.equal(drawn["topk_indices"], slots)
        assert [
            "topk_indices" in r.getMessage() and "AKLR_VALUES_DIR" in r.getMessage() for r in caplog.records
        ] == [True]


def test_ranks_draw_shared_inputs_alike() -> None:
    """``row_major_inputs`` of another rank: its shared inputs are rank 0's, the rest its own."""
    case = OpCase.of("muse_spark_moe_tail@1.0")
    first, second = case.inputs("numeric/0", rank=0), case.inputs("numeric/0", rank=1)
    for name, declaration in case.schema().model_dump(mode="json")["inputs"].items():
        if not torch.is_tensor(first.get(name)):
            continue
        same = torch.equal(first[name].view(torch.uint8), second[name].view(torch.uint8))
        assert same == bool(declaration.get("shared")), name
