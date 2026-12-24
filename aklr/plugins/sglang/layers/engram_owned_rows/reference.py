# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every hash column's rows, taken from the rank that owns the column."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["EngramOwnedRowsReference"]


class EngramOwnedRowsReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call, every rank's: the ranks' calls in rank order (each on its rank's device, read on
        ``rank``'s). Rank r's columns [r * k, (r + 1) * k) are its own values'."""
        values = calls[rank]["values"]
        n_cols = values.shape[1]
        k = n_cols // len(calls)
        out = torch.empty(values.shape, dtype=torch.float32, device=values.device)
        for owner, call in enumerate(calls):
            columns = slice(owner * k, (owner + 1) * k)
            out[:, columns] = call["values"][:, columns].float().to(values.device)
        return {"out": out.to(values.dtype)}
