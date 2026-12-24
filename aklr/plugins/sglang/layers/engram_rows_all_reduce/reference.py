# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rows' sum: every rank's words as 64-bit integers, added in rank order, wrapped to 32 bits two's-complement."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["EngramRowsAllReduceReference"]


class EngramRowsAllReduceReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call, every rank's alike: the ranks' words summed modulo 2**32 (each on its
        rank's device, read on ``rank``'s)."""
        import torch

        device = calls[rank]["inp"].device
        total = calls[0]["inp"].to(device, torch.int64)
        for call in calls[1:]:
            total = total + call["inp"].to(device, torch.int64)
        wrapped = torch.remainder(total + 2**31, 2**32) - 2**31
        return {"out": wrapped.to(torch.int32)}
