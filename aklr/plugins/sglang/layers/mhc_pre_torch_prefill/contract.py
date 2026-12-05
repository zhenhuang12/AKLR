# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""mHC pre as sglang runs it in torch (sglang.kernels.ops.layernorm.mhc._mhc_pre_torch) for a
prefill's tokens, more than mhc_pre_torch@1.0 takes. Same computation, inputs, outputs, reference
and incumbent; what differs is the size, where the incumbent's cost is no longer its launches but
the float32 copy of the four streams and its projection."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import axis
from aklr.plugins.sglang.layers.mhc_pre_torch_prefill.baseline import MhcPreTorchPrefillBaseline
from aklr.plugins.sglang.layers.mhc_torch.contract import MAX_TOKENS, MHC_PRE_TORCH

__all__ = ["CONTRACTS", "MHC_PRE_TORCH_PREFILL"]

# built anew, not copied: a copy would keep what MHC_PRE_TORCH derived from its own inputs
MHC_PRE_TORCH_PREFILL = OpContract(
    **{
        **{name: getattr(MHC_PRE_TORCH, name) for name in OpContract.model_fields},
        "contract_id": "mhc_pre_torch_prefill@1.0",
        "description": (
            "sglang's mHC pre in torch (_mhc_pre_torch, the path of a HIP arch without aiter's "
            "mHC such as gfx942) on a prefill's tokens: mix four residual streams into a layer "
            "input and derive the post mixes. The incumbent copies the bfloat16 streams to "
            "float32, squares and projects them (aten::mm), then mixes them under the pre "
            "weights, twice a layer of every prefill chunk."
        ),
        "op_type": "mhc_pre_torch_prefill",
        "axes": {
            **MHC_PRE_TORCH.axes,
            "n_tokens": axis("Tokens of a prefill chunk.", MAX_TOKENS + 1, 65536, is_var=True, any_size=True),
        },
        "baseline": MhcPreTorchPrefillBaseline(),
    }
)

CONTRACTS = (MHC_PRE_TORCH_PREFILL,)
