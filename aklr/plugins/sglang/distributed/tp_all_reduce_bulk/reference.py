# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The group's sum: every rank's rows in float32, added in rank order, rounded to the input's dtype once."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["TpAllReduceBulkReference"]


class TpAllReduceBulkReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call, every rank's: the ranks' calls in rank order (each on its rank's device, read on
        ``rank``'s)."""
        device = calls[rank]["inp"].device
        total = calls[0]["inp"].float().to(device)
        for call in calls[1:]:
            total = total + call["inp"].float().to(device)
        return {"out": total.to(calls[rank]["inp"].dtype)}
