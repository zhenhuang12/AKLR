# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's attention query projection on SGLang's gfx950 HIP path (``MQALayer._forward_prepare``): wqkv_a,
the query norm's MXFP8 quantization, wq_b and the K store that ropes the query, in one op."""

from aklr.plugins.sglang.models.deepseek_v4_q_proj.api import deepseek_v4_q_proj

__all__ = ["deepseek_v4_q_proj"]
