# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""mHC post as sglang runs it in torch (sglang.kernels.ops.layernorm.mhc._mhc_post_torch), where
aiter's mHC is off: every HIP arch but gfx950, gfx942 among them. The op is aiter's mhc_post; what
differs is the incumbent a kernel is measured against, and that the output is always residual's
dtype (sglang's type_as(x), x and residual both bfloat16)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import DTypeSpec, axis
from aklr.plugins.aiter.provider.mhc.contract import MHC_POST
from aklr.plugins.sglang.layers.mhc_post_torch.baseline import MhcPostTorchBaseline

__all__ = ["CONTRACTS", "MHC_POST_TORCH"]

# built anew, not copied: a copy would keep what MHC_POST derived from its own inputs
MHC_POST_TORCH = OpContract(
    **{
        **{name: getattr(MHC_POST, name) for name in OpContract.model_fields},
        "contract_id": "mhc_post_torch@1.0",
        "description": (
            "sglang's mHC post in torch (_mhc_post_torch, the path of a HIP arch without aiter's "
            "mHC such as gfx942): out[t, j] = post_mix[t, j] * x[t] + sum_i comb_mix[t, i, j] * "
            "residual[t, i], four new streams from four old ones and the layer output. The "
            "incumbent broadcasts a float32 [tokens, 4, 4, hidden] product (aten::mul) and sums "
            "it (aten::sum), then adds (aten::add) and rounds (aten::copy_), twice a layer."
        ),
        "op_type": "mhc_post_torch",
        "axes": {
            **MHC_POST.axes,
            "n_tokens": axis("Tokens of a step.", 1, 65536, is_var=True, any_size=True),
        },
        "outputs": {
            "out": MHC_POST.outputs["out"].model_copy(update={"dtype": DTypeSpec(same_as_tensor="residual")})
        },
        "baseline": MhcPostTorchBaseline(),
    }
)

CONTRACTS = (MHC_POST_TORCH,)
