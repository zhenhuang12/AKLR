# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final, NamedTuple

from pydantic import PositiveInt, ValidationError, field_validator, model_validator

from aklr.core.contract import expr, locate, op, semantics, spec
from aklr.core.contract.registry import ContractRegistry, UnknownContractError
from aklr.core.contract.spec import Language, WorkloadSpec, axes_text
from aklr.core.contract.spec._sources import write_bytes_atomically
from aklr.core.platform.device import DeviceTarget

__all__ = [
    "CallRecord",
    "Mix",
    "MixedSchema",
    "MixedWorkload",
    "VALUES_DIR_NAME",
    "SchemaCalls",
    "ValuesRecord",
    "append_values",
    "call_line_parts",
    "export_schemas",
    "main",
    "mix_schemas",
    "read_calls",
    "read_values",
    "repository_errors",
    "values_line",
    "values_line_head",
    "write_call_lines",
    "write_calls",
]

# The aklr package directory: export never writes into it.
_AKLR_DIR: Final = Path(__file__).resolve().parents[2]
_CALLS_PATTERN: Final = "calls.pid*.jsonl"
_VALUES_PATTERN: Final = "values.pid*.jsonl"
# under an export directory: the tensors recorded whole (``semantics.write_values_file``)
VALUES_DIR_NAME: Final = "values"
# Once per process: a restarted container reuses pids, and every save rewrites one file.
_RUN_ID: Final = uuid.uuid4().hex[:8]


def _registered_op_packages() -> list[str]:
    return sorted({c.op_package for c in ContractRegistry.default().contracts()})


class CallRecord(spec.FrozenModel):
    """One counted kind of call: the facts the runtime saw, never a verdict."""

    contract_id: spec.ContractId
    point: spec.PointSpec | None  # None: out of contract
    scalars: dict[str, int | float | bool]  # only the scalars the call gave
    fallback_reason: str | None  # None: a kernel served it; else a FallbackReason value
    target: DeviceTarget  # the device the calls ran on
    n_calls: PositiveInt

    @field_validator("target")
    @classmethod
    def _check_complete_target(cls, target: DeviceTarget) -> DeviceTarget:
        if not target.is_complete:
            raise ValueError("a call record's target names both arch and hardware")
        return target

    @model_validator(mode="after")
    def _check_point_contract(self) -> CallRecord:
        if self.point is not None and self.point.contract_id != self.contract_id:
            raise ValueError(f"point.contract_id {self.point.contract_id!r} is not {self.contract_id!r}")
        return self

    def line(self) -> str:
        return semantics.sorted_key_json(self.model_dump(mode="json"))


def write_calls(export_dir: Path, calls: Iterable[CallRecord]) -> Path:
    """Replace this process's call file by a whole snapshot of ``calls``, one sorted
    line each (no calls: an empty file); the path."""
    return write_call_lines(export_dir, map(CallRecord.line, calls))


def call_line_parts(record: CallRecord) -> tuple[str, str]:
    """``record``'s line (``CallRecord.line``) but for its count: the text before the count
    and the text after it."""
    data = record.model_dump(mode="json", exclude={"n_calls"})
    before = semantics.sorted_key_json({k: v for k, v in data.items() if k < "n_calls"})
    after = semantics.sorted_key_json({k: v for k, v in data.items() if k > "n_calls"})
    return f'{before.removesuffix("}")},"n_calls":', f",{after.removeprefix('{')}"


def write_call_lines(export_dir: Path, lines: Iterable[str]) -> Path:
    """``write_calls`` of records given as their lines."""
    path = export_dir / f"calls.pid{os.getpid()}.{_RUN_ID}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{line}\n" for line in sorted(lines))
    write_bytes_atomically(path, text.encode())
    return path


def read_calls(directory: Path) -> list[CallRecord]:
    """Every call file in ``directory`` merged (counts of otherwise equal records
    added), sorted by line text. Raises one ``ValueError`` listing every bad line."""
    merged: dict[str, CallRecord] = {}  # by the line of the record with n_calls 1
    errors = []
    for path in sorted(directory.glob(_CALLS_PATTERN)):
        text = path.read_text(encoding="utf-8")
        lines = text.removesuffix("\n").split("\n") if text else []
        for number, line in enumerate(lines, 1):
            try:
                record = CallRecord.model_validate_json(line)
            except ValidationError as e:
                errors += op.OpContract.error_lines(f"{path}:{number}", None, e)
                continue
            key = record.model_copy(update={"n_calls": 1}).line()
            if (seen := merged.get(key)) is not None:
                record = seen.model_copy(update={"n_calls": seen.n_calls + record.n_calls})
            merged[key] = record
    if errors:
        raise ValueError("\n".join(errors))
    return sorted(merged.values(), key=CallRecord.line)


class ValuesRecord(spec.FrozenModel):
    """The in-contract calls of one values line: where they were made and what their index
    tensors held."""

    contract_id: spec.ContractId
    axes: dict[str, int]  # the Point's present var axes: a workload's
    scalars: dict[str, int | float | bool]  # only the scalars the call gave
    point: spec.PointSpec
    target: DeviceTarget
    # each recorded tensor input's values: the runs ``semantics.encode_runs`` wrote, or the
    # file under ``VALUES_DIR_NAME`` that holds them whole; None: a call the recorder did not
    # read (it reads the larger tensors of one call a second), or one inside a graph capture
    values: dict[str, tuple[spec.Run, ...] | spec.ValuesFile | None]
    # made while a CUDA graph was captured: counted once, however often the graph replays
    captured: bool = False
    # made in a step the engine serves from a graph's replay, which this run ran eagerly to
    # record it (``replayed_step``): counted call by call, with its values
    replayed: bool = False
    n_calls: PositiveInt


def values_line_head(record: CallRecord, axes: Mapping[str, int]) -> str:
    """The start of the values lines of the calls ``record`` counts, at var ``axes``: all
    but their values."""
    data = record.model_dump(mode="json", include={"contract_id", "scalars", "point", "target"})
    head = {"contract_id": data["contract_id"], "axes": dict(axes), **data}
    return semantics.sorted_key_json(head).removesuffix("}")


def values_line(
    head: str,
    values: Mapping[str, Sequence[Sequence[int]] | Mapping[str, Any] | None],
    is_captured: bool,
    *,
    is_replayed: bool = False,
) -> str:
    """One call's values line: ``head`` (``values_line_head``) and its tensors' runs or
    ``ValuesFile`` json."""
    captured = ',"captured":true' if is_captured else ',"replayed":true' if is_replayed else ""
    return f'{head},"values":{json.dumps(values, separators=(",", ":"))}{captured}}}'


def append_values(export_dir: Path, lines: Iterable[str]) -> Path:
    """Append ``lines`` (``values_line``) to this process's values file; the path."""
    path = export_dir / f"values.pid{os.getpid()}.{_RUN_ID}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write("".join(f"{line}\n" for line in lines))
    return path


def read_values(directory: Path) -> list[ValuesRecord]:
    """Every values file in ``directory`` merged (equal lines counted), sorted by line
    text. A file's last line without its newline is a write cut short and is left out.
    Raises one ``ValueError`` listing every bad line."""
    n_calls_by_line: Counter[str] = Counter()
    where: dict[str, str] = {}
    for path in sorted(directory.glob(_VALUES_PATTERN)):
        lines = path.read_text(encoding="utf-8").split("\n")[:-1]
        n_calls_by_line.update(lines)
        for number, line in enumerate(lines, 1):
            where.setdefault(line, f"{path}:{number}")
    records, errors = [], []
    for line, n_calls in sorted(n_calls_by_line.items()):
        try:
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError("not a json object")  # noqa: TRY004, TRY301
            records.append(ValuesRecord.model_validate({**data, "n_calls": n_calls}))
        except ValidationError as e:
            errors += op.OpContract.error_lines(where[line], None, e)
        except ValueError as e:
            errors.append(f"{where[line]}: {e}")
    if errors:
        raise ValueError("\n".join(errors))
    return records


class SchemaCalls(NamedTuple):
    """The calls at the Points of one schema file: added, or committed and serving."""

    # <op>/impls/<language>/<schema_name>/<uuid>.json, under the export dir or aklr/plugins/aiter/
    relative_path: PurePosixPath
    is_added: bool
    # (axes_text, n_calls): most calls first, then by axes_text
    calls: tuple[tuple[str, int], ...]
    # served: call targets kernel.targets does not match, sorted; added: ()
    mismatched_targets: tuple[DeviceTarget, ...]


class _ServingSchema(NamedTuple):
    relative_path: PurePosixPath  # <op>/impls/<language>/<schema_name>/<uuid>.json
    targets: tuple[DeviceTarget, ...]  # its kernel.targets


class _ServedCalls(NamedTuple):
    n_calls_by_axes: Counter[str]  # by axes_text
    mismatched_targets: set[DeviceTarget]  # the schema's targets do not match


class _PendingSchema(NamedTuple):
    contract: op.OpContract
    point: spec.PointSpec  # the first call's: the Points of a name share one schema
    workloads: dict[str, WorkloadSpec]  # by sorted_key_json: one per (axes, scalars)
    n_calls_by_workload: Counter[str]  # by the same key
    targets: set[DeviceTarget]  # of the calls


# (op_package, schema name, frozenset(axes.items())): a Point, whatever the axis order
_PointKey = tuple[str, str, frozenset[tuple[str, int]]]


def _sorted_calls(n_calls_by_axes: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(n_calls_by_axes.items(), key=lambda item: (-item[1], item[0])))


def export_schemas(
    calls_dir: Path | None,
    records: Iterable[CallRecord],
    export_dir: Path,
    *,
    language: Language,
) -> list[SchemaCalls]:
    """Write into ``export_dir`` a ``language`` schema for each schema name whose called
    Points no committed schema serves; every schema file the calls reach, sorted by
    path."""
    if export_dir.resolve().is_relative_to(_AKLR_DIR):
        raise ValueError(f"{export_dir}: inside the aklr source tree; export never writes the repository")
    errors: list[str] = []
    # every committed schema file, of any language, by the Points it serves
    serving: dict[_PointKey, _ServingSchema] = {}
    for pkg in _registered_op_packages():
        op_dir = locate.op_dir(pkg)
        for path in locate.committed_schema_paths(op_dir):
            try:
                s = ContractRegistry.default().parse_schema(path.read_bytes(), str(path))
            except OSError as e:
                errors.append(f"{path}: {e.strerror or e}")
                continue
            except ValueError as e:
                errors.append(str(e))
                continue
            serving_schema = _ServingSchema(
                PurePosixPath(path.relative_to(op_dir.parent)),
                s.kernel.targets,
            )
            for w in s.workloads:
                serving.setdefault((pkg, s.name, frozenset(w.axes.items())), serving_schema)
    pending: dict[tuple[str, str], _PendingSchema] = {}
    served: dict[PurePosixPath, _ServedCalls] = {}
    for record in records:
        if (point := record.point) is None:
            continue
        try:
            contract = ContractRegistry.default().get(record.contract_id)
        except UnknownContractError:
            errors.append(f"{calls_dir}: {record.contract_id}: unknown contract")
            continue
        try:
            contract.check_point(point)
            # no kernel serves a Point outside the domain, such as an idle rank's call of no rows
            if not contract.domain.contains(point):
                continue
            workload = contract.workload_for(point, record.scalars)
        except ValueError as e:
            errors.append(f"{calls_dir}: {point.key()}: {e}")
            continue
        pkg, name = contract.op_package, contract.name_at(point)
        serving_schema = serving.get((pkg, name, frozenset(workload.axes.items())))
        if serving_schema is not None:
            calls = served.setdefault(serving_schema.relative_path, _ServedCalls(Counter(), set()))
            calls.n_calls_by_axes[axes_text(workload.axes)] += record.n_calls
            if not DeviceTarget.matches_target(record.target, serving_schema.targets):
                calls.mismatched_targets.add(record.target)
            continue
        p = pending.setdefault((pkg, name), _PendingSchema(contract, point, {}, Counter(), set()))
        key = semantics.sorted_key_json(workload.model_dump(mode="json"))
        p.workloads.setdefault(key, workload)
        p.n_calls_by_workload[key] += record.n_calls
        p.targets.add(record.target)
    files: dict[Path, bytes] = {}
    results = []
    for (pkg, name), p in sorted(pending.items()):
        # per Point, the most called scalars; ties to the least key: order-independent
        keys_by_axes: dict[str, list[str]] = {}
        for key, w in p.workloads.items():
            keys_by_axes.setdefault(axes_text(w.axes), []).append(key)
        workloads = [
            p.workloads[min(keys, key=lambda k: (-p.n_calls_by_workload[k], k))]
            for keys in keys_by_axes.values()
        ]
        kernel = spec.KernelSpec(
            language=language,
            targets=DeviceTarget.normalize_targets(list(p.targets)),
            entry_point=f"kernel{spec.SOURCE_SUFFIXES[language][0]}::run",
            sources=(),
        )
        narrowed = p.contract.narrow(p.point, workloads=workloads, kernel=kernel)
        relative_path = locate.op_dir(pkg).name / narrowed.relative_path()
        path = export_dir / relative_path
        errors += p.contract.schema_errors(path, narrowed)
        files[path] = narrowed.schema_text().encode()
        n_calls_by_axes: Counter[str] = Counter()
        for key, w in p.workloads.items():
            n_calls_by_axes[axes_text(w.axes)] += p.n_calls_by_workload[key]
        results.append(SchemaCalls(relative_path, True, _sorted_calls(n_calls_by_axes), ()))
    for relative_path, calls in served.items():
        mismatched = (
            DeviceTarget.normalize_targets(list(calls.mismatched_targets)) if calls.mismatched_targets else ()
        )
        results.append(SchemaCalls(relative_path, False, _sorted_calls(calls.n_calls_by_axes), mismatched))
    if errors:  # without repeats: each call of an unknown contract_id reports it
        raise ValueError("\n".join(dict.fromkeys(errors)))
    # replace the earlier export's files that are still empty: filled ones hold a kernel's sources
    stale_paths = [
        stale
        for pkg in _registered_op_packages()
        for stale in locate.committed_schema_paths(export_dir / locate.op_dir(pkg).name)
        if json.loads(stale.read_bytes()).get("kernel", {}).get("sources") == []
    ]
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomically(path, data)
    for stale in stale_paths:
        if stale not in files:  # a file written just now has no sources either
            stale.unlink()
    return sorted(results, key=lambda r: r.relative_path)


class MixedWorkload(NamedTuple):
    """One representative workload of a schema name's recorded calls."""

    axes: dict[str, int]
    weight: float | None  # its stratum's share of the name's calls; None: left out
    is_traced: bool  # it carries recorded values
    n_calls: int  # the calls it stands for
    n_records: int  # the distinct recorded calls (axes, scalars, values) among them


class MixedSchema(NamedTuple):
    """The schema file ``mix_schemas`` wrote for one schema name."""

    contract_id: str
    name: str
    relative_path: PurePosixPath  # <op>/impls/<language>/<schema_name>/<uuid>.json under the export dir
    sha256: str  # of the file's bytes
    n_calls: int
    n_points: int  # distinct axes points called
    n_captured: int  # calls made inside a graph capture
    n_replayed: int  # calls of a step the engine replays, recorded eagerly
    workloads: tuple[MixedWorkload, ...]  # in the file's order

    @property
    def is_weighted(self) -> bool:
        """Whether the workloads carry weights: not when most calls are graph captures,
        which count once however often their graph replays."""
        return 2 * self.n_captured <= self.n_calls


class Mix(NamedTuple):
    schemas: tuple[MixedSchema, ...]  # sorted by path
    n_no_point: int  # calls out of contract
    n_outside_domain: int  # calls at a Point outside their contract's domain


class _MixRecord(NamedTuple):
    workload: dict[str, Any]  # a WorkloadSpec's json: axes, scalars and the recorded values
    cost: int  # the product of its free var axes (``_free_axes``)
    n_calls: int
    n_captured: int
    n_replayed: int


class _MixPending(NamedTuple):
    contract: op.OpContract
    point: spec.PointSpec
    records: dict[str, _MixRecord]  # by sorted_key_json of the workload
    targets: set[DeviceTarget]


def _free_axes(contract: op.OpContract) -> frozenset[str]:
    """The var axes of ``contract`` that no equality constraint derives from the others:
    ``n_cols == ceil_div(n_k, 256) * 256`` makes ``n_cols`` a function of ``n_k``, and a cost
    that counted both would count the keys twice."""
    derived = set()
    for text in contract.constraints:
        left, equals, right = text.partition("==")
        axis = left.strip()
        if equals and axis in contract.var_axes and expr.parse(right.strip()).symbols - {axis}:
            derived.add(axis)
    return frozenset(contract.var_axes) - derived


def _middle(stratum: Sequence[tuple[str, _MixRecord]]) -> tuple[str, _MixRecord]:
    """The record of a cost-ordered ``stratum`` at which half of its calls x cost is reached:
    as costly as the stratum's calls typically are, where its most called record is its
    cheapest once every call's recorded values differ."""
    half = sum(r.n_calls * r.cost for _, r in stratum) / 2
    reached = 0
    for key, record in stratum:
        reached += record.n_calls * record.cost
        if reached >= half:
            return key, record
    return stratum[-1]


def _size_key(workload: Mapping[str, Any]) -> str:
    """What the calls of one size share: ``workload`` less its values."""
    return semantics.sorted_key_json({k: v for k, v in workload.items() if k != "values"})


def _nearest_read(
    stratum: Sequence[tuple[str, _MixRecord]], middle: tuple[str, _MixRecord], read_sizes: Collection[str]
) -> tuple[str, _MixRecord]:
    """``middle``, or the record of ``stratum`` with values nearest to it in cost when no call
    of its size was read (``read_sizes``): the recorder reads the larger tensors of one call in
    many, so among thousands of sizes most have no read call, and a read call of a size close
    by is a call the workload made where the middle's values would be drawn."""
    record = middle[1]
    if "values" in record.workload or _size_key(record.workload) in read_sizes:
        return middle
    read = [(abs(r.cost - record.cost), -r.n_calls, key) for key, r in stratum if "values" in r.workload]
    if not read:
        return middle
    key = min(read)[2]
    return key, dict(stratum)[key]


def _representatives(records: Mapping[str, _MixRecord], top: int) -> list[tuple[dict[str, Any], int, int]]:
    """At most ``top`` (workload, n_calls, n_records) standing for ``records``: sorted by
    cost and cut into ``top`` strata of equal calls x cost (a record goes where its middle
    falls), each stratum gives the record at its own middle (``_middle``, or ``_nearest_read``
    of it) with the stratum's calls; those at one axes point are merged into the most called."""
    read_sizes = {_size_key(r.workload) for r in records.values() if "values" in r.workload}
    ordered = sorted(records.items(), key=lambda item: (item[1].cost, item[0]))
    total = sum(r.n_calls * r.cost for _, r in ordered)
    strata: dict[int, list[tuple[str, _MixRecord]]] = {}
    before = 0
    for key, record in ordered:
        weight = record.n_calls * record.cost
        strata.setdefault(top * (2 * before + weight) // (2 * total), []).append((key, record))
        before += weight
    merged: dict[str, list[tuple[tuple[int, int, str], int, int]]] = {}
    for stratum in strata.values():
        key, record = _nearest_read(stratum, _middle(stratum), read_sizes)
        merged.setdefault(axes_text(record.workload["axes"]), []).append(
            ((-record.n_calls, record.cost, key), sum(r.n_calls for _, r in stratum), len(stratum))
        )
    return [
        (records[min(parts)[0][2]].workload, sum(p[1] for p in parts), sum(p[2] for p in parts))
        for parts in merged.values()
    ]


def _with_read_values(workload: dict[str, Any], records: Mapping[str, _MixRecord]) -> dict[str, Any]:
    """``workload`` with the values of a recorded call of its axes and scalars, when it has
    none: the recorder reads the larger tensors of one call a second, so the calls it did not
    read are most of a size's calls and stand for it, and the most called one it read is a
    call of that size as the workload made it."""
    if "values" in workload:
        return workload
    same = [
        (-r.n_calls, key)
        for key, r in records.items()
        if "values" in r.workload and {**r.workload, "values": None} == {**workload, "values": None}
    ]
    return {**workload, "values": records[min(same)[1]].workload["values"]} if same else workload


def mix_schemas(
    calls_dir: Path,
    export_dir: Path,
    *,
    language: Language,
    contract_id: str | None = None,
    top: int = 8,
) -> Mix:
    """Write into ``export_dir`` one kernel-less ``language`` schema per schema name called
    in ``calls_dir``, holding at most ``top`` workloads that stand for the name's recorded
    calls (``_representatives``), each with its ``weight`` and, where the values files
    recorded them, its ``values``; the files of values kept whole are copied beside the
    schemas, into ``export_dir/values``. The values files are read when there are any, else
    the calls files. Whether a committed schema serves a Point does not matter: the mix
    describes the calls, whoever serves them."""
    if export_dir.resolve().is_relative_to(_AKLR_DIR):
        raise ValueError(f"{export_dir}: inside the aklr source tree; export never writes the repository")
    if top < 1:
        raise ValueError(f"--top {top}: at least 1")
    calls = read_calls(calls_dir)
    # (contract_id, point, scalars, target, values, n_calls, n_captured, n_replayed) of the
    # in-contract calls
    sources: list[
        tuple[str, spec.PointSpec, Mapping[str, Any], DeviceTarget, Mapping[str, Any], int, int, int]
    ]
    if values := read_values(calls_dir):
        sources = [
            (
                v.contract_id,
                v.point,
                v.scalars,
                v.target,
                v.values,
                v.n_calls,
                v.n_calls * v.captured,
                v.n_calls * v.replayed,
            )
            for v in values
        ]
    else:
        sources = [
            (c.contract_id, c.point, c.scalars, c.target, {}, c.n_calls, 0, 0)
            for c in calls
            if c.point is not None
        ]
    chosen = [s for s in sources if contract_id is None or s[0] == contract_id]
    n_no_point = sum(c.n_calls for c in calls if c.point is None and contract_id in (None, c.contract_id))
    n_outside_domain = 0
    errors: list[str] = []
    pending: dict[tuple[str, str], _MixPending] = {}
    for record_contract_id, point, scalars, target, recorded, n_calls, n_captured, n_replayed in chosen:
        try:
            contract = ContractRegistry.default().get(record_contract_id)
        except UnknownContractError:
            errors.append(f"{calls_dir}: {record_contract_id}: unknown contract")
            continue
        try:
            contract.check_point(point)
            if not contract.domain.contains(point):
                n_outside_domain += n_calls
                continue
            workload = contract.workload_for(point, scalars).model_dump(mode="json")
        except ValueError as e:
            errors.append(f"{calls_dir}: {point.key()}: {e}")
            continue
        # all of a call's index tensors or none: a recorded start beside a drawn end is no call
        if recorded and all(runs is not None for runs in recorded.values()):
            workload["values"] = {
                name: held.model_dump(mode="json") if isinstance(held, spec.ValuesFile) else held
                for name, held in recorded.items()
            }
        key = semantics.sorted_key_json(workload)
        p = pending.setdefault(
            (contract.op_package, contract.name_at(point)), _MixPending(contract, point, {}, set())
        )
        free = _free_axes(contract)
        cost = math.prod(v for a, v in workload["axes"].items() if a in free)
        seen = p.records.get(key, _MixRecord(workload, cost, 0, 0, 0))
        p.records[key] = seen._replace(
            n_calls=seen.n_calls + n_calls,
            n_captured=seen.n_captured + n_captured,
            n_replayed=seen.n_replayed + n_replayed,
        )
        p.targets.add(target)
    files: dict[Path, bytes | Path] = {}  # a schema's bytes, or the values file to copy
    schemas = []
    for (pkg, name), p in sorted(pending.items()):
        n_calls = sum(r.n_calls for r in p.records.values())
        n_captured = sum(r.n_captured for r in p.records.values())
        is_weighted = 2 * n_captured <= n_calls
        representatives = [
            (_with_read_values(workload, p.records), n_stood_for, n_records)
            for workload, n_stood_for, n_records in _representatives(p.records, top)
        ]
        for workload, _, _ in representatives:
            for held in workload.get("values", {}).values():
                if isinstance(held, Mapping):
                    name = f"{held['sha256']}.bin"
                    source = calls_dir / VALUES_DIR_NAME / name
                    if source.is_file():
                        files[export_dir / VALUES_DIR_NAME / name] = source
                    else:
                        errors.append(f"{source}: a values line names this file, and it is not there")
        kernel = spec.KernelSpec(
            language=language,
            targets=DeviceTarget.normalize_targets(list(p.targets)),
            entry_point=f"kernel{spec.SOURCE_SUFFIXES[language][0]}::run",
            sources=(),
        )
        narrowed = p.contract.narrow(
            p.point,
            workloads=[
                workload | ({"weight": calls_stood_for / n_calls} if is_weighted else {})
                for workload, calls_stood_for, _ in representatives
            ],
            kernel=kernel,
        )
        relative_path = locate.op_dir(pkg).name / narrowed.relative_path()
        path = export_dir / relative_path
        errors += p.contract.schema_errors(path, narrowed)
        files[path] = narrowed.schema_text().encode()
        stood_for = {axes_text(w["axes"]): (n, n_records) for w, n, n_records in representatives}
        schemas.append(
            MixedSchema(
                contract_id=p.contract.contract_id,
                name=name,
                relative_path=relative_path,
                sha256=hashlib.sha256(files[path]).hexdigest(),
                n_calls=n_calls,
                n_points=len({axes_text(r.workload["axes"]) for r in p.records.values()}),
                n_captured=n_captured,
                n_replayed=sum(r.n_replayed for r in p.records.values()),
                workloads=tuple(
                    MixedWorkload(dict(w.axes), w.weight, bool(w.values), *stood_for[axes_text(w.axes)])
                    for w in narrowed.workloads
                ),
            )
        )
    if errors:
        raise ValueError("\n".join(dict.fromkeys(errors)))
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomically(path, data.read_bytes() if isinstance(data, Path) else data)
    return Mix(tuple(sorted(schemas, key=lambda s: s.relative_path)), n_no_point, n_outside_domain)


def _print_mix(mix: Mix) -> None:
    for schema in mix.schemas:
        print(
            f"mixed    {schema.relative_path}   {len(schema.workloads)} workloads for "
            f"{schema.n_calls} calls at {schema.n_points} distinct points   (sources empty: fill kernel.sources)"
        )
        for w in schema.workloads:
            weight = "-" if w.weight is None else f"{w.weight:.4f}"
            traced = "  traced" if w.is_traced else ""
            print(
                f"  {axes_text(w.axes)}  weight {weight}  stands for {w.n_records} distinct recorded "
                f"calls ({w.n_calls} calls){traced}"
            )
        if not schema.is_weighted:
            print(
                f"  weights left out: {schema.n_captured} of {schema.n_calls} calls were made inside a "
                "graph capture, and a graph's replays are not counted"
            )
    print(
        f"{sum(s.n_calls for s in mix.schemas)} calls at {sum(s.n_points for s in mix.schemas)} distinct "
        f"points; {mix.n_no_point} calls had no point, {mix.n_outside_domain} were outside their "
        "contract's domain (in no workload)"
    )
    files = [
        {
            "contract_id": s.contract_id,
            "name": s.name,
            "relative_path": str(s.relative_path),
            "sha256": s.sha256,
            "total_calls": s.n_calls,
            "distinct_points": s.n_points,
            "captured_share": s.n_captured / s.n_calls,
            "replayed_share": s.n_replayed / s.n_calls,
            "workloads": [
                {"axes": w.axes, "weight": w.weight, "traced": w.is_traced, "calls": w.n_calls}
                for w in s.workloads
            ],
        }
        for s in mix.schemas
    ]
    print(f"mix: {json.dumps(files, separators=(',', ':'))}")


def repository_errors() -> list[str]:
    """``export check``: every problem of the repository's schemas and ``impls/``
    layout, per op. No GPU or environment; never raises."""
    errors = []
    for pkg in _registered_op_packages():
        schemas, schema_errors = ContractRegistry.default().read_schemas(pkg)
        errors += schema_errors
        errors += [f"{path}: {e}" for path, s in schemas if (e := s.kernel.requires_error) is not None]
        impls_dir = locate.op_dir(pkg) / "impls"
        for entry in sorted(impls_dir.iterdir()) if impls_dir.is_dir() else ():
            if not (entry.is_dir() and entry.name in spec.LANGUAGES):
                errors.append(f"{entry}: orphan: impls/ holds only {list(spec.LANGUAGES)} directories")
                continue
            for name_dir in sorted(entry.iterdir()):
                if not name_dir.is_dir():
                    errors.append(f"{name_dir}: orphan: impls/<language>/ holds only <name> directories")
                    continue
                errors += [
                    f"{f}: not a schema json"
                    for f in sorted(name_dir.iterdir())
                    if not (f.is_file() and f.suffix == ".json")
                ]
    return errors


def main(argv: Sequence[str], *, export_dir: Path | None) -> int:
    """``python -m aklr export [check|mix] [--from D] [--to D] [--language L]``, and for
    mix ``[--contract ID] [--top K]``; ``export_dir`` defaults both directories and is
    ``None`` only for check."""
    parser = argparse.ArgumentParser(prog="python -m aklr export")
    parser.add_argument("command", nargs="?", choices=["check", "mix"])
    parser.add_argument("--from", dest="calls_dir", type=Path, metavar="DIR")
    parser.add_argument("--to", dest="export_dir", type=Path, metavar="DIR")
    parser.add_argument("--language", choices=spec.LANGUAGES, help="of the new schema files")
    parser.add_argument("--contract", metavar="ID", help="mix: only this contract's calls")
    parser.add_argument("--top", type=int, metavar="K", help="mix: the most workloads a schema gets (8)")
    args = parser.parse_args(argv)
    if args.command == "check":
        if args.calls_dir or args.export_dir or args.language:
            parser.error("export check takes no --from, --to or --language")
        errors = repository_errors()
        for line in errors:
            print(line, file=sys.stderr)
        return int(bool(errors))
    if args.command != "mix" and (args.contract is not None or args.top is not None):
        parser.error("--contract and --top are export mix's")
    if args.language is None and len(spec.LANGUAGES) > 1:
        parser.error(f"--language is required: one of {list(spec.LANGUAGES)}")
    language = args.language or spec.LANGUAGES[0]
    assert export_dir is not None
    calls_dir, export_dir = args.calls_dir or export_dir, args.export_dir or export_dir
    if args.command == "mix":
        try:
            mix = mix_schemas(
                calls_dir,
                export_dir,
                language=language,
                contract_id=args.contract,
                top=8 if args.top is None else args.top,
            )
        except (OSError, ValueError) as e:
            print(e, file=sys.stderr)
            return 1
        if not mix.schemas:
            print(f"no call to mix in {calls_dir}", file=sys.stderr)
            return 1
        _print_mix(mix)
        return 0
    try:
        records = read_calls(calls_dir)
        if not records:
            print(f"no calls.*.jsonl in {calls_dir}", file=sys.stderr)
            return 1
        results = export_schemas(calls_dir, records, export_dir, language=language)
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    for schema_calls in results:
        relative_path, is_added, calls, mismatched_targets = schema_calls
        status = "added" if is_added else "served"
        line = f"{status:<8} {relative_path}   {len(calls)} workloads  "
        line += " ".join(f"{axes}:{n_calls}" for axes, n_calls in calls)
        if is_added:
            line += "   (sources empty: fill kernel.sources)"
        elif mismatched_targets:
            targets = ", ".join(str(t) for t in mismatched_targets)
            line += f"   (target mismatch: called on {targets}, which falls back)"
        print(line)
    if n_calls := sum(r.n_calls for r in records if r.point is None):
        print(f"{n_calls} calls had no point (fallback only)")
    registry = ContractRegistry.default()
    if n_calls := sum(
        r.n_calls
        for r in records
        if r.point is not None and not registry.get(r.contract_id).domain.contains(r.point)
    ):
        print(f"{n_calls} calls were outside their contract's domain (fallback only)")
    return 0
