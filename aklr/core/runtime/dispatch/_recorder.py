# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pydantic import ValidationError

from aklr.core.contract import semantics
from aklr.core.contract.export import (
    VALUES_DIR_NAME,
    CallRecord,
    append_values,
    call_line_parts,
    values_line,
    values_line_head,
    write_call_lines,
)
from aklr.core.contract.fastkey import CallArgs, FastKey, FastKeyCodec
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import ContractId, PointSpec, ScalarSpec, TensorSpec
from aklr.core.platform.device import DeviceTarget
from aklr.core.platform.env import DEFAULT_EXPORT_VALUES_MAX_BYTES

if TYPE_CHECKING:
    from aklr.core.runtime.dispatch._dispatcher import FallbackReason

__all__ = ["CallRecorder", "is_in_replayed_step", "replayed_step"]

_LOGGER = logging.getLogger(__name__)

# One process reads the tensors it does not read on every call at most this often: a copy of
# megabytes to the CPU, which a serving engine must not pay on every call
_READ_INTERVAL_S = 1.0
# ... and a record key it has not read yet after this long, so that a rare size is read too
_NEW_KEY_READ_INTERVAL_S = 0.1
# ... and never sooner than this many times what the last read took: a prefill's top-k slots
# are tens of megabytes, and reading them is at most a hundredth of the process's time
_READ_COST_FACTOR = 100
# ... or this many times, for a record key not read yet
_NEW_KEY_READ_COST_FACTOR = 10
# the dtypes of an index: an integer tensor of another one (uint8, bool) is data
_INDEX_DTYPES = frozenset({"int32", "int64"})


# whether the caller is inside ``replayed_step``; a serving engine runs its steps on one thread
_IS_IN_REPLAYED_STEP = False


@contextmanager
def replayed_step() -> Iterator[None]:
    """Around a step the engine serves from a CUDA graph's replay, run eagerly so that its
    calls can be recorded: a graph's capture is recorded once and its tensors cannot be read,
    so a recording run turns the graphs off and says here which calls they would have held.
    Their values lines are marked ``replayed``."""
    global _IS_IN_REPLAYED_STEP  # noqa: PLW0603
    was, _IS_IN_REPLAYED_STEP = _IS_IN_REPLAYED_STEP, True
    try:
        yield
    finally:
        _IS_IN_REPLAYED_STEP = was


def is_in_replayed_step() -> bool:
    """Whether the caller is inside ``replayed_step``."""
    return _IS_IN_REPLAYED_STEP


class _ValueNames(NamedTuple):
    """The tensor inputs of a contract whose values are recorded."""

    every_call: tuple[str, ...]  # one dimension, integer: small, read on every call
    some_calls: tuple[str, ...]  # the others: read of one call every ``_READ_INTERVAL_S``


def _is_row_major(contract: OpContract, name: str) -> bool:
    """Whether no layout variant of ``contract`` stores ``name`` otherwise: recorded values
    are row-major, and a tensor stored in a layout is not."""
    return all(name not in variant.layouts for variant in contract.layout_variants.by_name.values())


class _RecordKey(NamedTuple):
    contract_id: ContractId
    fast_key: FastKey | None
    scalars: tuple[tuple[str, bool | int | float], ...]
    reason: FallbackReason | None

    @classmethod
    def from_call(
        cls,
        contract: OpContract,
        fast_key: FastKey | None,
        call: CallArgs,
        reason: FallbackReason | None,
    ) -> _RecordKey:
        if fast_key is None:
            scalars = ()
        else:
            scalars = tuple(
                (name, spec.normalize(call[name]))
                for name, spec in contract.inputs.items()
                if isinstance(spec, ScalarSpec) and call[name] is not None
            )
        return cls(contract.contract_id, fast_key, scalars, reason)

    def to_call_record(self, point: PointSpec | None, target: DeviceTarget, n_calls: int) -> CallRecord:
        return CallRecord(
            contract_id=self.contract_id,
            point=point,
            scalars=dict(self.scalars),
            fallback_reason=None if self.reason is None else self.reason.value,
            target=target,
            n_calls=n_calls,
        )


class CallRecorder:
    """Counts this process's calls by record key while exporting, and keeps its call file.
    With ``records_values`` it also appends a line per in-contract call to its values file:
    the values of the call's index tensors, which are the integer tensor inputs of one
    dimension and the int32 and int64 ones of more, and of the tensors ``value_names`` adds
    for a contract. A tensor of one dimension is read on every call; the others, which run to
    megabytes, of one call a second and for at most a hundredth of the
    process's time. Values no runs hold are written whole to a file under
    ``values/``, until those files reach ``max_value_bytes``."""

    __slots__ = (
        "_codecs",
        "_has_unsaved_key",
        "_has_warned_save_failure",
        "_has_warned_values_failure",
        "_extra_value_names",
        "_has_warned_value_bytes",
        "_line_parts",
        "_max_value_bytes",
        "_read_at",
        "_read_cost",
        "_read_keys",
        "_saved_at",
        "_value_bytes",
        "_value_heads",
        "_value_lines",
        "_value_names",
        "_values_flushed_at",
        "_warned_scalar_contract_ids",
        "calls",
        "export_dir",
        "target",
    )
    calls: Counter[_RecordKey]
    export_dir: Path
    target: DeviceTarget | None
    _codecs: dict[ContractId, FastKeyCodec]
    _has_unsaved_key: bool  # a record key counted since the last save began
    _has_warned_save_failure: bool
    _has_warned_values_failure: bool
    # a record key's line around its count: a save writes every key, and forming a record
    # costs tens of microseconds, which thousands of keys turn into a stall of the caller
    _line_parts: dict[_RecordKey, tuple[str, str]]
    _saved_at: float  # time.monotonic() when the last save began
    # a record key's values lines but for their values; None: the key has no complete record
    _value_heads: dict[_RecordKey, str | None]
    _value_lines: list[str] | None  # not yet in the values file; None: values are not recorded
    _value_names: dict[ContractId, _ValueNames]
    _extra_value_names: dict[ContractId, frozenset[str]]  # what ``value_names`` adds
    _read_at: float  # time.monotonic() when the last read of the tensors of ``some_calls`` ended
    _read_cost: float  # the seconds that read took
    _read_keys: set[_RecordKey]  # the record keys one of whose calls was read so
    _value_bytes: int  # written to the files of whole tensors
    _max_value_bytes: int
    _has_warned_value_bytes: bool
    _values_flushed_at: float  # time.monotonic() when the last flush began
    _warned_scalar_contract_ids: set[ContractId]

    def __init__(
        self,
        export_dir: Path,
        target: DeviceTarget | None,
        previous_recorder: CallRecorder | None = None,
        *,
        records_values: bool = False,
        value_names: Mapping[str, Collection[str]] | None = None,
        max_value_bytes: int = DEFAULT_EXPORT_VALUES_MAX_BYTES,
    ) -> None:
        self._extra_value_names = {}
        for contract_id, names in (value_names or {}).items():
            contract = ContractRegistry.default().get(contract_id)
            for name in names:
                if not isinstance(contract.inputs.get(name), TensorSpec):
                    raise ValueError(f"{contract_id}: {name} is not a tensor input")
                if not _is_row_major(contract, name):
                    raise ValueError(f"{contract_id}: {name} is stored in a layout, and values are row-major")
            self._extra_value_names[contract.contract_id] = frozenset(names)
        self.export_dir = export_dir
        if previous_recorder is None:
            self.calls = Counter()
            self._codecs = {}
            self.target = target
        else:
            self.calls = previous_recorder.calls
            self._codecs = previous_recorder._codecs
            self.target = previous_recorder.target if target is None else target
        self._has_warned_save_failure = False
        self._line_parts = {}
        # -inf: the first new key saves at once
        self._has_unsaved_key, self._saved_at = False, float("-inf")
        self._warned_scalar_contract_ids = set()
        self._has_warned_values_failure = False
        self._value_heads, self._value_names = {}, {}
        self._value_lines = [] if records_values else None
        if previous_recorder is not None and records_values:
            self._value_lines += previous_recorder._value_lines or []
        self._values_flushed_at = float("-inf")  # the first line is written at once
        self._read_at, self._read_cost, self._read_keys = float("-inf"), 0.0, set()
        self._value_bytes = 0 if previous_recorder is None else previous_recorder._value_bytes
        self._max_value_bytes, self._has_warned_value_bytes = max_value_bytes, False

    def count(
        self,
        contract: OpContract,
        fast_key: FastKey | None,
        call: CallArgs,
        reason: FallbackReason | None,
    ) -> None:
        """Count one call; the first new key, and then at most one per second, saves the file."""
        contract_id = contract.contract_id
        if fast_key is not None and contract_id not in self._codecs:
            self._codecs[contract_id] = FastKeyCodec.from_contract(contract)
        try:
            record_key = _RecordKey.from_call(contract, fast_key, call, reason)
        except ValueError:
            if contract_id not in self._warned_scalar_contract_ids:
                self._warned_scalar_contract_ids.add(contract_id)
                _LOGGER.warning(
                    "%s: scalars %r cannot be normalized; calls like this one are served but not recorded",
                    contract_id,
                    {
                        name: call[name]
                        for name, spec in contract.inputs.items()
                        if isinstance(spec, ScalarSpec)
                    },
                )
            return
        if record_key not in self.calls:
            self._has_unsaved_key = True
        self.calls[record_key] += 1
        # a save rewrites every key, so one per new key is O(N^2) over a token-count sweep;
        # checked on every call so a held key does not wait for exit (killed workers never
        # reach atexit)
        # shortcut: a fixed 1 s; past ~100k keys a save itself nears 1 s, scale the interval
        # by the save's cost then
        if self._has_unsaved_key and time.monotonic() - self._saved_at >= 1.0:
            self.save_or_warn()
        if self._value_lines is not None and fast_key is not None:
            # a diagnostic's extra: whatever fails in it, the call is served
            try:
                self._record_values(contract, record_key, call)
            except Exception as e:  # noqa: BLE001
                self._value_lines = None
                _LOGGER.warning("cannot record call values, serving on without them: %r", e)

    def _record_values(self, contract: OpContract, record_key: _RecordKey, call: CallArgs) -> None:
        """Buffer one in-contract call's values line; at most once a second the buffer is
        written. A call inside a graph capture is marked and its tensors are not read: a
        copy to the CPU synchronizes, which a capture does not allow."""
        import torch

        contract_id = contract.contract_id
        if (names := self._value_names.get(contract_id)) is None:
            names = self._value_names[contract_id] = self._names_of(contract)
        if record_key not in self._value_heads:
            point = self._codecs[contract_id].to_point(record_key.fast_key)
            absent = contract.absent_axes(point.attrs)
            axes = {a: point.axes[a] for a in contract.var_axes if a not in absent}
            try:
                record = record_key.to_call_record(point, self.target, 1)
                self._value_heads[record_key] = values_line_head(record, axes)
            except ValidationError:  # no complete target: the calls file cannot hold it either
                self._value_heads[record_key] = None
        if (head := self._value_heads[record_key]) is None:
            return
        try:
            is_captured = torch.cuda.is_current_stream_capturing()
        except RuntimeError:  # a torch built without a GPU
            is_captured = False
        now = time.monotonic()
        if record_key in self._read_keys:
            interval = max(_READ_INTERVAL_S, _READ_COST_FACTOR * self._read_cost)
        else:
            interval = max(_NEW_KEY_READ_INTERVAL_S, _NEW_KEY_READ_COST_FACTOR * self._read_cost)
        is_read = not is_captured and now - self._read_at >= interval
        has_read = False
        values: dict[str, list[list[int]] | dict[str, object] | None] = {}
        for name in (*names.every_call, *names.some_calls):
            if not isinstance(tensor := call.get(name), torch.Tensor):
                continue
            held = None
            is_index = not (tensor.dtype.is_floating_point or tensor.dtype.is_complex)
            if not is_captured and name in names.every_call:
                held = semantics.encode_runs(tensor)
            elif is_read and is_index:
                held, has_read = semantics.encode_runs(tensor), True
            if held is None and is_read:
                held, has_read = self._whole(tensor), True
            values[name] = held
        if has_read:
            self._read_at = time.monotonic()
            self._read_cost = self._read_at - now
            self._read_keys.add(record_key)
        self._value_lines.append(values_line(head, values, is_captured, is_replayed=_IS_IN_REPLAYED_STEP))
        if time.monotonic() - self._values_flushed_at >= 1.0:
            self.flush_values_or_warn()

    def _names_of(self, contract: OpContract) -> _ValueNames:
        every_call, some_calls = [], []
        extra = self._extra_value_names.get(contract.contract_id, frozenset())
        for name, spec in contract.inputs.items():
            if not isinstance(spec, TensorSpec):
                continue
            dtypes = contract.dtypes_of(name)
            if all(len(shape) == 1 for shape in spec.shape_cases(None)) and all(
                semantics.DTYPE_TRAITS[dtype].is_integral for dtype in dtypes
            ):
                every_call.append(name)
            elif name in extra or (
                all(str(getattr(d, "value", d)) in _INDEX_DTYPES for d in dtypes)
                and _is_row_major(contract, name)
            ):
                some_calls.append(name)
        return _ValueNames(tuple(every_call), tuple(some_calls))

    def _whole(self, tensor: object) -> dict[str, object] | None:
        """The ``ValuesFile`` json of ``tensor`` written whole; None once the files reached
        ``max_value_bytes``, which one warning says."""
        if self._value_bytes + tensor.numel() * tensor.element_size() > self._max_value_bytes:
            if not self._has_warned_value_bytes:
                self._has_warned_value_bytes = True
                _LOGGER.warning(
                    "the value files reached %d bytes: no further tensor is recorded whole",
                    self._max_value_bytes,
                )
            return None
        entry, n_bytes = semantics.write_values_file(self.export_dir / VALUES_DIR_NAME, tensor)
        self._value_bytes += n_bytes
        return entry

    def flush_values_or_warn(self) -> None:
        """Append the buffered values lines to this process's values file; an ``OSError``
        is only warned about, once, and its lines are dropped."""
        if not self._value_lines:
            return
        lines, self._value_lines = self._value_lines, []
        self._values_flushed_at = time.monotonic()
        try:
            append_values(self.export_dir, lines)
        except OSError as e:
            if not self._has_warned_values_failure:
                self._has_warned_values_failure = True
                _LOGGER.warning("cannot write value records, serving on: %s", e)

    def save(self) -> None:
        """Rewrite this process's call file from the counted calls; an ``OSError`` propagates."""
        # before the snapshot: a key counted meanwhile stays unsaved
        self._has_unsaved_key, self._saved_at = False, time.monotonic()
        lines = []
        for record_key, n_calls in list(self.calls.items()):
            if (parts := self._line_parts.get(record_key)) is None:
                point = (
                    None
                    if record_key.fast_key is None
                    else self._codecs[record_key.contract_id].to_point(record_key.fast_key)
                )
                parts = call_line_parts(record_key.to_call_record(point, self.target, n_calls))
                self._line_parts[record_key] = parts
            lines.append(f"{parts[0]}{n_calls}{parts[1]}")
        write_call_lines(self.export_dir, lines)

    def save_or_warn(self) -> None:
        """``save``, but an ``OSError`` is only warned about, once; the buffered values lines
        are written too."""
        self.flush_values_or_warn()
        try:
            self.save()
        except OSError as e:
            if not self._has_warned_save_failure:
                self._has_warned_save_failure = True
                _LOGGER.warning("cannot write call records, serving on: %s", e)
