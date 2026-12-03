# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""mHC pre as sglang runs it in torch (sglang.kernels.ops.layernorm.mhc._mhc_pre_torch), where
aiter's mHC is off: every HIP arch but gfx950, gfx942 among them. The op is aiter's mhc_pre
without the rms norm of the layer input; what differs is the incumbent a kernel is measured
against."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import axis
from aklr.plugins.aiter.provider.mhc.contract import MHC_PRE
from aklr.plugins.sglang.layers.mhc_torch.baseline import MhcPreTorchBaseline

__all__ = ["CONTRACTS", "MAX_TOKENS", "MHC_PRE_TORCH"]

# A decode or verify step's tokens. A prefill's stay on torch: there the launches are few against
# the arithmetic.
MAX_TOKENS = 256

# built anew, not copied: a copy would keep what MHC_PRE derived from its own inputs
MHC_PRE_TORCH = OpContract(
    **{
        **{name: getattr(MHC_PRE, name) for name in OpContract.model_fields},
        "contract_id": "mhc_pre_torch@1.0",
        "description": (
            "sglang's mHC pre in torch (_mhc_pre_torch, the path of a HIP arch without aiter's "
            "mHC such as gfx942): mix four residual streams into a layer input and derive the "
            "post mixes. A profile shows the incumbent as about 170 short torch kernels a call "
            "and no kernel of its own: aten::sum (reduce_kernel), aten::add "
            "(vectorized_elementwise_kernel) and aten::div (elementwise_kernel_manual_unroll) "
            "of the 20 Sinkhorn normalizations, aten::mul, aten::sigmoid, aten::softmax, "
            "aten::pow, aten::mean and one aten::mm, twice a layer of every decode step."
        ),
        "op_type": "mhc_torch",
        "axes": {
            **MHC_PRE.axes,
            "n_tokens": axis("Tokens of a decode step.", 1, MAX_TOKENS, is_var=True, any_size=True),
        },
        "attrs": {},
        "inputs": {name: spec for name, spec in MHC_PRE.inputs.items() if name != "norm_weight"},
        "baseline": MhcPreTorchBaseline(),
    }
)

CONTRACTS = (MHC_PRE_TORCH,)
