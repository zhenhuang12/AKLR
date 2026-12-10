# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang builds that routes name besides releases.

``DSV41_MODEL_IMAGE`` is the sglang of InferenceX's MI355X image for DeepSeek-V4.1-Flash
(``lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021``), a development build before 0.5.22 that
``==0.5.22`` does not admit. The routes that name it were read against that build's targets."""

DSV41_MODEL_IMAGE = "0.5.22.dev20261021"
