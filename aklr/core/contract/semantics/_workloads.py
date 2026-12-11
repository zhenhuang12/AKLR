# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._distributions import _DISTRIBUTION_ADAPTER
from ._dtypes import dtype_storage_shape, torch_dtypes

if TYPE_CHECKING:
    from torch import Tensor

_LOGGER = logging.getLogger(__name__)

# The directory of the files a workload's ``values`` name (``write_values_file``). Unset: such
# a tensor is drawn from its distribution, with a warning.
ENV_VALUES_DIR = "AKLR_VALUES_DIR"
# the tensors drawn for want of ENV_VALUES_DIR that a warning already named
_WARNED_DRAWN: set[tuple[str, str]] = set()

# the most runs ``encode_runs`` writes for one tensor
MAX_RUNS = 1024
# the most arithmetic runs ``encode_runs`` folds into repeats before it gives up
_MAX_PLAIN_RUNS = 64 * MAX_RUNS


def sorted_key_json(value: Any) -> str:
    """The one text of a json value: sorted keys, no whitespace, UTF-8 kept."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def derive_seed(*parts: str | int) -> int:
    """A 64-bit seed: the first 8 bytes of ``sha256(sorted_key_json(parts))``, big-
    endian."""
    digest = hashlib.sha256(sorted_key_json(list(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def workload_hash(name: str, workload: Mapping[str, Any]) -> str:
    """First 16 hex digits of sha256 of ``sorted_key_json([name, axes, scalars])`` of a
    ``WorkloadSpec`` dump: the root of every seed of the workload, so the same Point
    and scalars get the same values whichever file serves them."""
    text = sorted_key_json([name, workload["axes"], workload.get("scalars", {})])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _folded(runs: list[list[int]]) -> list[list[int]]:
    """``runs`` with each stretch of two or more runs of one step and count, whose firsts
    rise by one amount, as a repeat ``[first, step, count, repeat, rise]``."""
    folded, i = [], 0
    while i < len(runs):
        first, step, count = runs[i]
        j = i + 1
        if j < len(runs) and runs[j][1:] == [step, count]:
            rise = runs[j][0] - first
            j += 1
            while j < len(runs) and runs[j][1:] == [step, count] and runs[j][0] - runs[j - 1][0] == rise:
                j += 1
            folded.append([first, step, count, j - i, rise])
        else:
            folded.append([first, step, count])
        i = j
    return folded


def n_run_values(runs: Sequence[Sequence[int]]) -> int:
    """How many values ``runs`` (``encode_runs``) hold."""
    return sum(run[2] * (run[3] if len(run) == 5 else 1) for run in runs)


def encode_runs(tensor: Tensor, max_runs: int = MAX_RUNS) -> list[list[int]] | None:
    """The row-major values of an integer ``tensor`` as runs: an arithmetic run ``[first,
    step, count]``, taken as long as its step holds (a lone value's step is 0), or a repeat
    ``[first, step, count, repeat, rise]``, that many such runs back to back whose firsts
    rise by ``rise``. A ramp is one run and a staircase one repeat: a prefill's key windows
    over pooled keys end at ``[k, 0, pool, n, 1]``. ``None`` when that takes more than
    ``max_runs``. One copy to the CPU, no loop over the values."""
    import numpy as np

    values = tensor.detach().reshape(-1).cpu().numpy().astype(np.int64, copy=False)
    n = len(values)
    if n < 2:
        return [[int(v), 0, 1] for v in values]
    steps = np.diff(values)
    # the last index of each stretch of equal steps; a run takes a stretch's rest and, to
    # reach the next run's first value, one step of the next: at most two stretches a run
    ends = np.flatnonzero(steps[1:] != steps[:-1])
    # before the list: one of millions of stretches takes most of a second to build
    if len(ends) + 1 > 2 * max(max_runs, _MAX_PLAIN_RUNS):
        return None
    ends = ends.tolist()
    ends.append(n - 2)
    runs, start, stretch = [], 0, 0
    while start < n - 1:
        while ends[stretch] < start:
            stretch += 1
        last = ends[stretch] + 1
        runs.append([int(values[start]), int(steps[start]), last - start + 1])
        start = last + 1
    if start == n - 1:
        runs.append([int(values[start]), 0, 1])
    if len(runs) > max_runs:
        runs = _folded(runs)
    return runs if len(runs) <= max_runs else None


def decode_runs(runs: Sequence[Sequence[int]]) -> Tensor:
    """The int64 values ``encode_runs`` wrote as ``runs``, one dimension."""
    import torch

    if not runs:
        return torch.empty(0, dtype=torch.int64)
    plain = []
    for run in runs:
        first, step, count = run[:3]
        repeat, rise = run[3:] if len(run) == 5 else (1, 0)
        plain += [[first + k * rise, step, count] for k in range(repeat)]
    firsts, steps, counts = torch.tensor(plain, dtype=torch.int64).unbind(1)
    starts = counts.cumsum(0) - counts
    offsets = torch.arange(int(counts.sum())) - starts.repeat_interleave(counts)
    return firsts.repeat_interleave(counts) + steps.repeat_interleave(counts) * offsets


def write_values_file(directory: Path, tensor: Tensor) -> tuple[dict[str, Any], int]:
    """``tensor``'s row-major bytes as ``directory/<sha256>.bin``: the ``ValuesFile`` json
    that names them, and the bytes written (0 when the file was there). One copy to the
    CPU."""
    import torch

    flat = tensor.detach().contiguous().reshape(-1).cpu()
    data = flat.view(torch.uint8).numpy().tobytes()
    sha256 = hashlib.sha256(data).hexdigest()
    entry = {"sha256": sha256, "dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape)}
    path = directory / f"{sha256}.bin"
    if path.exists():
        return entry, 0
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / f"{sha256}.{os.getpid()}.partial"
    partial.write_bytes(data)
    partial.replace(path)
    return entry, len(data)


@functools.lru_cache(maxsize=8)
def _values_file(path: Path, sha256: str, dtype: str) -> Tensor:
    import torch

    try:
        data = path.read_bytes()
    except OSError as e:
        raise ValueError(f"{path}: {e.strerror}") from None
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path}: its bytes are not of this sha256")
    torch_dtype = getattr(torch, dtype, None)
    if not isinstance(torch_dtype, torch.dtype):
        raise ValueError(f"{path}: {dtype!r} is no torch dtype")
    if len(data) % torch_dtype.itemsize:
        raise ValueError(f"{path}: {len(data)} bytes are no whole number of {dtype} values")
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(torch_dtype)


def read_values_file(directory: Path, values_file: Mapping[str, Any]) -> Tensor:
    """The tensor a ``ValuesFile`` json names in ``directory``, on the CPU, in its recorded
    dtype and shape. ``ValueError`` when the file is not there or is not the bytes its name
    says."""
    sha256, shape = values_file["sha256"], values_file["shape"]
    flat = _values_file(directory / f"{sha256}.bin", sha256, values_file["dtype"])
    if flat.numel() != math.prod(shape):
        raise ValueError(f"{directory / sha256}.bin: {flat.numel()} values are not of shape {list(shape)}")
    return flat.reshape(tuple(shape))


def _recorded(name: str, recorded: Any, dtype: str, dims: Sequence[int]) -> Tensor | None:
    """The tensor ``recorded`` (a workload's ``values`` item) holds for input ``name``, in the
    Point's storage dtype and shape; None: a file where no ``ENV_VALUES_DIR`` is set."""

    torch_dtype = torch_dtypes(dtype)[0]
    if not isinstance(recorded, Mapping):
        return decode_runs(recorded).to(torch_dtype).reshape(dtype_storage_shape(dtype, dims))
    directory = os.environ.get(ENV_VALUES_DIR)
    if not directory:
        if (name, recorded["sha256"]) not in _WARNED_DRAWN:
            _WARNED_DRAWN.add((name, recorded["sha256"]))
            _LOGGER.warning(
                "%s: its recorded values are the file %s.bin and %s names no directory: drawn from "
                "the contract's distribution instead, which is not the call that was recorded",
                name,
                recorded["sha256"],
                ENV_VALUES_DIR,
            )
        return None
    try:
        whole = read_values_file(Path(directory), recorded)
        if whole.dtype != torch_dtype:
            if whole.dtype.is_floating_point or torch_dtype.is_floating_point:
                raise ValueError(f"recorded as {recorded['dtype']}, and the Point stores {torch_dtype}")
            whole = whole.to(torch_dtype)
        if whole.numel() != math.prod(dtype_storage_shape(dtype, dims)):
            raise ValueError(
                f"recorded at shape {list(recorded['shape'])}, and the workload's is {list(dims)}"
            )
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from None
    return whole.reshape(dtype_storage_shape(dtype, dims)).clone()


def default_scalar(scalar_declaration: Mapping[str, Any]) -> bool | int | float:
    """A ``ScalarSpec`` dump's default: ``default``, else ``values[0]``, else 1.0
    clipped into ``interval``."""
    if scalar_declaration.get("default") is not None:
        return scalar_declaration["default"]
    if scalar_declaration.get("values"):
        return scalar_declaration["values"][0]
    lo, hi = scalar_declaration["interval"]
    return min(max(1.0, lo), hi)


def row_major_inputs(
    schema: Mapping[str, Any],
    workload: Mapping[str, Any],
    distributions: Mapping[str, Mapping[str, Any]],
    *,
    input_set: str,
    device: str,
    rank: int = 0,
) -> dict[str, Any]:
    """Every present input of ``workload`` row-major, drawn on ``device``, in schema order;
    ``rank`` > 0 draws another rank's own inputs, rank 0 those of a one-rank call. A ranks
    contract's ``shared`` inputs are drawn from rank 0's seed whatever ``rank``: every rank
    gets the same values. The values depend on the device's generator: a GPU's differ from
    the CPU's and between GPU models. A tensor named in the workload's ``values`` is not
    drawn: it holds those recorded values, whatever the input set and rank. Values kept in
    a file are read from the directory ``ENV_VALUES_DIR`` names; where it names none the
    tensor is drawn after all, and a warning says so."""
    import torch

    symbols = {
        name: axis["expr"] if axis["kind"] == "derived" else axis["lo"]
        for name, axis in schema["axes"].items()
        if axis["kind"] == "derived" or not axis["is_var"]
    }
    symbols.update(workload["axes"])
    root_hash = workload_hash(schema["name"], workload)
    # a shared input is the group's: every rank draws rank 0's values
    group_seed = derive_seed(root_hash, input_set)
    input_set_seed = derive_seed(root_hash, input_set, *([rank] if rank else []))
    scalars = workload.get("scalars", {})
    values = workload.get("values", {})
    inputs = {}
    for name, declaration in schema["inputs"].items():
        if name in scalars:
            is_own = input_set == "workload"
            inputs[name] = scalars[name] if is_own else default_scalar(declaration)
        elif name in distributions:
            dims = [d if isinstance(d, int) else symbols[d] for d in declaration["shape"]]
            dtype = declaration["dtype"]["any_of"][0]
            if name in values and (recorded := _recorded(name, values[name], dtype, dims)) is not None:
                inputs[name] = recorded.to(device)
                continue
            seed = derive_seed(
                group_seed if declaration.get("shared") else input_set_seed, "initialize", name
            )
            generator = torch.Generator(device).manual_seed(seed)
            try:
                with torch.device(device):
                    inputs[name] = _DISTRIBUTION_ADAPTER.validate_python(distributions[name]).sample(
                        dtype_storage_shape(dtype, dims), dtype, generator
                    )
            except ValueError as e:
                raise ValueError(f"{name}: {e}") from None
    return inputs
