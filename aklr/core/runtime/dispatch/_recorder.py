# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pydantic import ValidationError

from aklr.core.contract import semantics
from aklr.core.contract.export import (
    CallRecord,
    append_values,
    call_line_parts,
    values_line,
    values_line_head,
    write_call_lines,
)
from aklr.core.contract.fastkey import CallArgs, FastKey, FastKeyCodec
from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import ContractId, PointSpec, ScalarSpec, TensorSpec
from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from aklr.core.runtime.dispatch._dispatcher import FallbackReason

__all__ = ["CallRecorder"]

_LOGGER = logging.getLogger(__name__)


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
    the values of the call's index tensors."""

    __slots__ = (
        "_codecs",
        "_has_unsaved_key",
        "_has_warned_save_failure",
        "_has_warned_values_failure",
        "_line_parts",
        "_saved_at",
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
    _value_names: dict[ContractId, tuple[str, ...]]  # the tensor inputs whose values are recorded
    _values_flushed_at: float  # time.monotonic() when the last flush began
    _warned_scalar_contract_ids: set[ContractId]

    def __init__(
        self,
        export_dir: Path,
        target: DeviceTarget | None,
        previous_recorder: CallRecorder | None = None,
        *,
        records_values: bool = False,
    ) -> None:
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
            names = self._value_names[contract_id] = tuple(
                name
                for name, spec in contract.inputs.items()
                if isinstance(spec, TensorSpec)
                and all(len(shape) == 1 for shape in spec.shape_cases(None))
                and all(semantics.DTYPE_TRAITS[dtype].is_integral for dtype in contract.dtypes_of(name))
            )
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
        values = {
            name: None if is_captured else semantics.encode_runs(tensor)
            for name in names
            if isinstance(tensor := call.get(name), torch.Tensor)
        }
        self._value_lines.append(values_line(head, values, is_captured))
        if time.monotonic() - self._values_flushed_at >= 1.0:
            self.flush_values_or_warn()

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
