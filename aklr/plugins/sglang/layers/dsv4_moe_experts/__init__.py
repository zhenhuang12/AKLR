# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's MoE experts with the shared expert fused last, benchmarked on the routing decode sees."""

from aklr.plugins.sglang.layers.dsv4_moe_experts.api import deepseek_v4_moe_experts

__all__ = ["deepseek_v4_moe_experts"]
