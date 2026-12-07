# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import json
from pathlib import Path, PurePosixPath

import pytest

from aklr.core.contract import export
from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.contract.registry import ContractRegistry
from tests.op_case import KERNEL_TARGET, OpCase


class TestExport:
    """Call-file reading and schema export."""

    def test_read_calls_merges_call_files(self, tmp_path: Path) -> None:
        point = OpCase.of("gemm@1.0").point
        record = export.CallRecord(
            contract_id=point.contract_id,
            point=point,
            scalars={},
            fallback_reason=None,
            target=KERNEL_TARGET,
            n_calls=2,
        )
        (tmp_path / "calls.pid1.jsonl").write_text(record.model_dump_json() + "\n")
        (tmp_path / "calls.pid2.jsonl").write_text(
            record.model_copy(update={"n_calls": 3}).model_dump_json() + "\n"
        )
        assert export.read_calls(tmp_path) == [record.model_copy(update={"n_calls": 5})]

    @pytest.mark.parametrize("sources, kept", [([], False), ([{"path": "k.py"}], True)])
    def test_export_schemas_writes_unserved_points_only(
        self, tmp_path: Path, sources: list, kept: bool
    ) -> None:
        registry = ContractRegistry.default()
        case = OpCase.of("gemm@1.0")
        gemm_dir = op_dir(case.contract.op_package)
        schemas = {
            path: registry.parse_schema(path.read_bytes(), str(path))
            for path in committed_schema_paths(gemm_dir)
        }
        committed_path, committed = next(
            (path, schema) for path, schema in schemas.items() if schema.contract_id == case.contract_id
        )
        records = [
            export.CallRecord(
                contract_id=case.contract_id,
                point=point,
                scalars={},
                fallback_reason=None,
                target=KERNEL_TARGET,
                n_calls=1,
            )
            for point in (committed.point(committed.workloads[0].axes), case.point)
        ]
        export_dir = tmp_path / "export"
        seeded = export_dir / gemm_dir.name / "impls" / "flydsl" / "old" / "old.json"
        seeded.parent.mkdir(parents=True)
        seeded.write_text(json.dumps({"kernel": {"sources": sources}}))
        results = export.export_schemas(None, records, export_dir, language="flydsl")
        assert sorted(r.is_added for r in results) == [False, True]
        served, added = sorted(results, key=lambda r: r.is_added)
        assert served.relative_path == PurePosixPath(committed_path.relative_to(gemm_dir.parent))
        path = export_dir / added.relative_path
        assert sorted(export_dir.rglob("*.json")) == sorted([path] + ([seeded] if kept else []))
        schema = registry.parse_schema(path.read_bytes(), str(path))
        assert schema.point(schema.workloads[0].axes) == case.point
        # parsing then writing restores a schema byte for byte
        text = committed_path.read_bytes()
        assert registry.parse_schema(text, "copy").schema_text().encode() == text

    def test_a_point_outside_the_domain_is_skipped(self, tmp_path: Path) -> None:
        """An idle rank's call of no rows: no kernel can serve it, so it adds no schema."""
        case = OpCase.of("gemm@1.0")
        empty = case.point.model_copy(update={"axes": {**case.point.axes, "m": 0}})
        assert not case.contract.domain.contains(empty)
        record = export.CallRecord(
            contract_id=case.contract_id,
            point=empty,
            scalars={},
            fallback_reason="no_workload",
            target=KERNEL_TARGET,
            n_calls=3,
        )
        assert export.export_schemas(None, [record], tmp_path / "export", language="flydsl") == []

    def test_a_point_of_other_keys_is_an_error(self, tmp_path: Path) -> None:
        """A call recorded under another form of the contract is not taken as outside the domain."""
        case = OpCase.of("gemm@1.0")
        stale = case.point.model_copy(update={"axes": {**case.point.axes, "removed": 1}})
        record = export.CallRecord(
            contract_id=case.contract_id,
            point=stale,
            scalars={},
            fallback_reason="no_workload",
            target=KERNEL_TARGET,
            n_calls=1,
        )
        with pytest.raises(ValueError, match="axes"):
            export.export_schemas(None, [record], tmp_path / "export", language="flydsl")

    @pytest.mark.parametrize(
        ("language", "entry_point"),
        [("flydsl", "kernel.py::run"), ("hip", "kernel.hip::run")],
    )
    def test_export_entry_point_follows_the_language(
        self, tmp_path: Path, language: str, entry_point: str
    ) -> None:
        case = OpCase.of("gemm@1.0")
        record = export.CallRecord(
            contract_id=case.contract_id,
            point=case.point,
            scalars={},
            fallback_reason=None,
            target=KERNEL_TARGET,
            n_calls=1,
        )
        (added,) = export.export_schemas(None, [record], tmp_path, language=language)
        path = tmp_path / added.relative_path
        kernel = ContractRegistry.default().parse_schema(path.read_bytes(), str(path)).kernel
        assert (kernel.language, kernel.entry_point) == (language, entry_point)
        assert added.relative_path.parts[2] == language


def _mqa_record(n_q: int, n_k: int, n_calls: int = 1) -> export.CallRecord:
    """The served calls of the mqa case's schema name at ``n_q`` rows and ``n_k`` keys."""
    point = OpCase.of("fp8_mqa_logits@1.0").point
    axes = {**point.axes, "n_q": n_q, "n_k": n_k, "n_cols": -(-n_k // 256) * 256}
    point = point.model_copy(update={"axes": axes})
    return export.CallRecord(
        contract_id=point.contract_id,
        point=point,
        scalars={},
        fallback_reason=None,
        target=KERNEL_TARGET,
        n_calls=n_calls,
    )


@pytest.mark.parametrize("n_calls", [1, 12345])
def test_a_call_line_is_its_parts_around_its_count(n_calls: int) -> None:
    record = _mqa_record(8, 16, n_calls)
    before, after = export.call_line_parts(record)
    assert f"{before}{n_calls}{after}" == record.line()


def _values_lines(
    record: export.CallRecord, ends: list[list[int]] | None, captured: bool = False, replayed: bool = False
) -> str:
    """The values lines of ``record``'s calls: every row's window from key 0 to ``ends`` (runs)."""
    axes = {a: record.point.axes[a] for a in ("n_q", "n_k", "n_cols")}
    values = {"cu_starts": [[0, 0, axes["n_q"]]] if ends else None, "cu_ends": ends}
    line = export.values_line(export.values_line_head(record, axes), values, captured, is_replayed=replayed)
    return f"{line}\n" * record.n_calls


class TestMix:
    """``export mix``: a schema name's recorded calls as a few weighted, traced workloads."""

    # cost (rows x keys: n_cols follows from n_k) x calls: 24000, 9600, 16000, 32000
    _RECORDS = (_mqa_record(8, 300, 10), _mqa_record(8, 600, 2), _mqa_record(16, 1000), _mqa_record(16, 2000))

    def _calls_dir(self, tmp_path: Path, *, with_values: bool = True, captured: bool = False) -> Path:
        directory = tmp_path / "calls"
        export.write_calls(directory, self._RECORDS)
        if with_values:
            lines = [
                _values_lines(record, [[1, 1, record.point.axes["n_q"]]], captured)
                for record in self._RECORDS
            ]
            (directory / "values.pid1.jsonl").write_text("".join(lines))
        return directory

    def test_strata_of_equal_cost_give_the_record_at_their_middle(self, tmp_path: Path) -> None:
        """Two strata of the four recorded calls: the two cheap ones (33600) stand behind the one
        that reaches half of that, the two costly ones (48000) behind the costlier; the weights
        are the strata's shares of the calls, and the file is a schema of the contract that
        carries the recorded windows."""
        mix = export.mix_schemas(self._calls_dir(tmp_path), tmp_path / "out", language="triton", top=2)
        (schema,) = mix.schemas
        assert (schema.contract_id, schema.name) == ("fp8_mqa_logits@1.0", "fp8_mqa_logits_n_heads16")
        assert (schema.n_calls, schema.n_points, schema.n_captured) == (14, 4, 0)
        assert [(w.axes["n_k"], w.n_calls, w.n_records, w.is_traced) for w in schema.workloads] == [
            (300, 12, 2, True),
            (2000, 2, 2, True),
        ]
        assert [w.weight for w in schema.workloads] == [12 / 14, 2 / 14]
        path = tmp_path / "out" / schema.relative_path
        assert sorted((tmp_path / "out").rglob("*.json")) == [path]
        parsed = ContractRegistry.default().parse_schema(path.read_bytes(), str(path))
        assert parsed.kernel.sources == ()
        assert [w.values["cu_ends"] for w in parsed.workloads] == [((1, 1, 8),), ((1, 1, 16),)]
        assert sum(w.weight for w in parsed.workloads) == pytest.approx(1)

    def test_every_recorded_call_is_a_workload_when_top_allows(self, tmp_path: Path) -> None:
        mix = export.mix_schemas(self._calls_dir(tmp_path), tmp_path / "out", language="triton", top=64)
        assert [w.n_calls for w in mix.schemas[0].workloads] == [10, 2, 1, 1]

    def test_representatives_at_one_point_merge_into_the_most_called(self, tmp_path: Path) -> None:
        """One Point called with two sets of windows, each its own stratum: one workload of the
        most called windows, standing for both."""
        directory = tmp_path / "calls"
        directory.mkdir()
        record = _mqa_record(8, 300)
        lines = _values_lines(record.model_copy(update={"n_calls": 3}), [[300, 0, 8]])
        lines += _values_lines(record.model_copy(update={"n_calls": 5}), [[1, 1, 8]])
        (directory / "values.pid1.jsonl").write_text(lines)
        mix = export.mix_schemas(directory, tmp_path / "out", language="triton", top=2)
        (workload,) = mix.schemas[0].workloads
        assert (workload.weight, workload.n_calls, workload.n_records) == (1.0, 8, 2)
        path = tmp_path / "out" / mix.schemas[0].relative_path
        assert json.loads(path.read_text())["workloads"][0]["values"]["cu_ends"] == [[1, 1, 8]]

    def test_calls_files_alone_give_weights_without_values(self, tmp_path: Path) -> None:
        directory = self._calls_dir(tmp_path, with_values=False)
        mix = export.mix_schemas(directory, tmp_path / "out", language="triton", top=2)
        assert [(w.weight, w.is_traced) for w in mix.schemas[0].workloads] == [
            (12 / 14, False),
            (2 / 14, False),
        ]

    def test_a_replayed_step_recorded_eagerly_keeps_its_weights(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Calls of the step the engine replays, recorded with its graphs off, are counted call by
        call: the mix is weighted, and says which share of it they are."""
        directory = tmp_path / "calls"
        directory.mkdir()
        lines = "".join(_values_lines(r, [[1, 1, r.point.axes["n_q"]]], replayed=True) for r in self._RECORDS)
        (directory / "values.pid1.jsonl").write_text(lines)
        argv = ["mix", "--from", str(directory), "--to", str(tmp_path / "out"), "--language", "triton"]
        assert export.main([*argv, "--top", "2"], export_dir=tmp_path) == 0
        (file,) = json.loads(capsys.readouterr().out.splitlines()[-1].removeprefix("mix: "))
        assert (file["captured_share"], file["replayed_share"]) == (0.0, 1.0)
        assert [w["weight"] for w in file["workloads"]] == [12 / 14, 2 / 14]

    def test_graph_captures_leave_the_weights_out(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Calls recorded inside a graph capture say nothing of how often the graph replays: the
        same workloads, no weight, and the output says so."""
        directory = self._calls_dir(tmp_path, captured=True)
        argv = ["mix", "--from", str(directory), "--to", str(tmp_path / "out"), "--language", "triton"]
        assert export.main([*argv, "--top", "2"], export_dir=tmp_path) == 0
        out = capsys.readouterr().out
        assert "weights left out: 14 of 14 calls were made inside a graph capture" in out
        (file,) = json.loads(out.splitlines()[-1].removeprefix("mix: "))
        assert file["captured_share"] == 1.0
        assert [(w["axes"]["n_k"], w["weight"], w["calls"]) for w in file["workloads"]] == [
            (300, None, 12),
            (2000, None, 2),
        ]
        written = json.loads((tmp_path / "out" / file["relative_path"]).read_text())
        assert all("weight" not in w for w in written["workloads"])

    def test_mix_prints_its_workloads_and_the_same_bytes_every_time(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """One line per workload, the totals, and a last ``mix:`` line a caller parses; a second
        run over the same calls writes the same file and prints the same."""
        directory = self._calls_dir(tmp_path)
        outs = []
        for name in ("first", "second"):
            argv = ["mix", "--from", str(directory), "--to", str(tmp_path / name), "--language", "triton"]
            argv += ["--contract", "fp8_mqa_logits@1.0", "--top", "2"]
            assert export.main(argv, export_dir=tmp_path) == 0
            outs.append(capsys.readouterr().out)
        assert outs[0] == outs[1]
        lines = outs[0].splitlines()
        assert lines[1] == (
            "  n_q=8,n_k=300,n_cols=512  weight 0.8571  stands for 2 distinct recorded calls (12 calls)  traced"
        )
        assert lines[3].startswith("14 calls at 4 distinct points; 0 calls had no point, 0 were outside")
        (file,) = json.loads(lines[-1].removeprefix("mix: "))
        path = tmp_path / "first" / file["relative_path"]
        assert path.read_bytes() == (tmp_path / "second" / file["relative_path"]).read_bytes()
        assert file["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert {k: file[k] for k in ("contract_id", "name", "total_calls", "distinct_points")} == {
            "contract_id": "fp8_mqa_logits@1.0",
            "name": "fp8_mqa_logits_n_heads16",
            "total_calls": 14,
            "distinct_points": 4,
        }
        assert file["workloads"][1] == {
            "axes": {"n_q": 16, "n_k": 2000, "n_cols": 2048},
            "weight": 2 / 14,
            "traced": True,
            "calls": 2,
        }

    def test_another_contracts_calls_are_left_out(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        directory = self._calls_dir(tmp_path)
        argv = ["mix", "--from", str(directory), "--to", str(tmp_path / "out"), "--language", "triton"]
        assert export.main([*argv, "--contract", "gemm@1.0"], export_dir=tmp_path) == 1
        assert "no call to mix" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_a_call_whose_index_tensors_were_not_all_recorded_is_not_traced(self, tmp_path: Path) -> None:
        """A call with one tensor's values and not the other's would be a recorded start beside
        a drawn end, which is no call anybody made: its workload carries no values at all."""
        directory = tmp_path / "calls"
        directory.mkdir()
        record = _mqa_record(8, 300)
        axes = {a: record.point.axes[a] for a in ("n_q", "n_k", "n_cols")}
        head = export.values_line_head(record, axes)
        line = export.values_line(head, {"cu_starts": [[0, 0, 8]], "cu_ends": None}, False)
        (directory / "values.pid1.jsonl").write_text(f"{line}\n")
        mix = export.mix_schemas(directory, tmp_path / "out", language="triton", top=2)
        (workload,) = mix.schemas[0].workloads
        assert (workload.is_traced, workload.n_calls) == (False, 1)
        written = json.loads((tmp_path / "out" / mix.schemas[0].relative_path).read_text())
        assert "values" not in written["workloads"][0]

    def test_a_values_line_cut_short_is_left_out(self, tmp_path: Path) -> None:
        """A killed worker's last line has no newline; a bad line before it is an error."""
        record = _mqa_record(8, 300)
        line = _values_lines(record, [[1, 1, 8]])
        (tmp_path / "values.pid1.jsonl").write_text(line + line[:40])
        assert [r.n_calls for r in export.read_values(tmp_path)] == [1]
        (tmp_path / "values.pid2.jsonl").write_text(line[:40] + "\n" + line)
        with pytest.raises(ValueError, match=r"values\.pid2\.jsonl:1: "):
            export.read_values(tmp_path)


class TestMixWholeValues:
    """``export mix`` over calls whose index tensors were read for some calls only."""

    @staticmethod
    def _calls_dir(tmp_path: Path, *, with_file: bool = True, read_n_tokens: int = 96) -> tuple[Path, str]:
        """Six calls of the sparse MLA prefill case: five not read, one whose top-k slots are in a file."""
        point = OpCase.of("dsa_sparse_mla_prefill@1.0").point
        record = export.CallRecord(
            contract_id=point.contract_id,
            point=point,
            scalars={"sm_scale": 0.0625},
            fallback_reason=None,
            target=KERNEL_TARGET,
            n_calls=6,
        )
        directory = tmp_path / "calls"
        export.write_calls(directory, [record])
        data = bytes(range(256)) * 96
        sha256 = hashlib.sha256(data).hexdigest()
        if with_file:
            (directory / "values").mkdir()
            (directory / "values" / f"{sha256}.bin").write_bytes(data)
        axes = {a: point.axes[a] for a in ("n_tokens", "n_slots")}
        head = export.values_line_head(record, axes)
        raw = {"sha256": sha256, "dtype": "int32", "shape": [96, 64]}
        lines = [export.values_line(head, {"topk_indices": None}, False)] * 5
        if read_n_tokens != 96:
            read_point = point.model_copy(update={"axes": {**point.axes, "n_tokens": read_n_tokens}})
            record = record.model_copy(update={"point": read_point, "n_calls": 1})
            head = export.values_line_head(record, {**axes, "n_tokens": read_n_tokens})
            data = bytes(range(256)) * read_n_tokens
            raw = {"sha256": hashlib.sha256(data).hexdigest(), "dtype": "int32", "shape": [read_n_tokens, 64]}
            (directory / "values" / f"{raw['sha256']}.bin").write_bytes(data)
        lines.append(export.values_line(head, {"topk_indices": raw}, False))
        (directory / "values.pid1.jsonl").write_text("".join(f"{line}\n" for line in lines))
        return directory, sha256

    def test_a_workload_takes_the_values_of_a_call_of_its_size_that_was_read(self, tmp_path: Path) -> None:
        """The calls that were not read are most of a size's calls and stand for it; the workload
        carries the slots of the one that was read, and the file comes along."""
        directory, sha256 = self._calls_dir(tmp_path)
        mix = export.mix_schemas(directory, tmp_path / "out", language="triton", top=2)
        (workload,) = mix.schemas[0].workloads
        assert (workload.weight, workload.is_traced, workload.n_calls) == (1.0, True, 6)
        written = json.loads((tmp_path / "out" / mix.schemas[0].relative_path).read_text())
        assert written["workloads"][0]["values"] == {
            "topk_indices": {"sha256": sha256, "dtype": "int32", "shape": [96, 64]}
        }
        copied = tmp_path / "out" / "values" / f"{sha256}.bin"
        assert copied.read_bytes() == (directory / "values" / f"{sha256}.bin").read_bytes()

    def test_a_size_no_call_of_which_was_read_gives_way_to_the_nearest_call_that_was(
        self, tmp_path: Path
    ) -> None:
        """Calls of thousands of sizes are read one in many: where none of a workload's size was,
        the workload is the read call of its stratum nearest in cost, a call the workload made."""
        directory, _ = self._calls_dir(tmp_path, read_n_tokens=64)
        mix = export.mix_schemas(directory, tmp_path / "out", language="triton", top=1)
        (workload,) = mix.schemas[0].workloads
        assert (workload.axes["n_tokens"], workload.is_traced, workload.n_calls) == (64, True, 6)
        written = json.loads((tmp_path / "out" / mix.schemas[0].relative_path).read_text())
        assert written["workloads"][0]["values"]["topk_indices"]["shape"] == [64, 64]

    def test_a_values_line_naming_a_file_that_is_not_there_is_an_error(self, tmp_path: Path) -> None:
        directory, sha256 = self._calls_dir(tmp_path, with_file=False)
        with pytest.raises(ValueError, match=f"{sha256}.bin"):
            export.mix_schemas(directory, tmp_path / "out", language="triton", top=2)
