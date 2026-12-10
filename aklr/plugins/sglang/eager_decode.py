# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``AKLR_SGLANG_EAGER_DECODE=1``: sglang runs its decode step without CUDA graphs, for a run that records
the calls.

A call inside a graph's capture is recorded once, however often the graph replays, and its tensors cannot be
read: reading synchronizes, which a capture does not allow. So the decode step of a served model has no
recorded values and no call counts. In this mode the sglang plugin adds ``--cuda-graph-backend-decode
disabled`` to the server's command line before sglang parses it (sglang loads its plugins first), and this
route marks the calls of every forward sglang would have served from a decode graph, so that the records
tell them from a prefill's. Such a run is slower than the served one and is for recording only. Imported by
the sglang plugin in that mode only.

A draft step's batch is made while the scheduler's batch holds no input ids, so sglang counts none of its
tokens as real (``ForwardBatch.init_new``). The graph the served engine replays for the draft has a static
batch without that count and masks no row; the eager forward derives a local count of 0 from it and, with
expert parallelism, masks every row of the MoE as padding: on HIP ``topk_ids`` all 0 and the weights zeroed.
The route therefore takes that count off such a batch, so that the recorded draft calls hold the ids the
served engine routes by."""

from __future__ import annotations

import sys

from aklr.core.platform.env import ENV_SGLANG_EAGER_DECODE
from aklr.core.runtime.dispatch import replayed_step
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.versions import DSV41_MODEL_IMAGE

__all__ = ["start"]

_FLAG = "--cuda-graph-backend-decode"
# the releases whose ModelRunner._forward_raw and ForwardMode.is_cuda_graph were read
_VERSIONS = ("0.5.22", DSV41_MODEL_IMAGE)


def start() -> None:
    """Turn the decode graphs off on the command line sglang is about to parse; raises on a sglang whose
    decode step this module does not know, which would record a decode as a prefill."""
    installed = sglang_version()
    if not sglang_version_matches(installed, _VERSIONS):
        raise RuntimeError(
            f"{ENV_SGLANG_EAGER_DECODE}=1: sglang {installed} is not one of {', '.join(_VERSIONS)}, "
            "the releases whose decode step this mode marks"
        )
    kept, is_value = [], False
    for word in sys.argv:
        if is_value:
            is_value = False
        elif word == _FLAG:
            is_value = True
        elif not word.startswith(f"{_FLAG}="):
            kept.append(word)
    sys.argv[:] = [*kept, _FLAG, "disabled"]


@sglang_route(
    "sglang.srt.model_executor.model_runner.ModelRunner._forward_raw",
    versions=_VERSIONS,
    around=True,
)
def _forward_raw(forward_raw, self, forward_batch, *args, **kwargs):
    """sglang's forward of one batch; one whose mode a decode graph serves (decode, target verify, idle)
    runs inside ``replayed_step``."""
    mode = forward_batch.forward_mode
    if not mode.is_cuda_graph():
        return forward_raw(self, forward_batch, *args, **kwargs)
    if (
        not mode.is_idle()
        and forward_batch.global_num_token_non_padded is not None
        and forward_batch.global_num_token_non_padded_cpu == 0
    ):
        # a draft step: no token was counted, and the draft graph's batch has no count at all;
        # an idle batch's rows are fabricated and stay masked
        forward_batch.global_num_token_non_padded = None
        forward_batch.num_token_non_padded = None
    with replayed_step():
        return forward_raw(self, forward_batch, *args, **kwargs)
