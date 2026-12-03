# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform.env import ENV_DISABLE, ENV_EXPORT_VALUES, RuntimeEnv


class TestRuntimeEnv:
    """The ``AKLR_*`` variables parsed; a bad value is a ``ValueError``."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AKLR_EXPORT", "2"),
            ("AKLR_EXPORT_VALUES", "yes"),
            ("AKLR_MIN_SPEEDUP", "abc"),
            ("AKLR_MIN_SPEEDUP", "nan"),
        ],
    )
    def test_bad_value_raises(self, monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
        """``RuntimeEnv()`` raises ``ValueError`` naming the variable."""
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            RuntimeEnv()

    def test_disable_names_contracts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``AKLR_DISABLE=gemm@1.0,bmm@1.0`` disables those two contracts, not all."""
        monkeypatch.setenv(ENV_DISABLE, "gemm@1.0,bmm@1.0")
        env = RuntimeEnv()
        assert env.disabled_contracts == {"gemm@1.0", "bmm@1.0"}
        assert not env.is_all_disabled

    def test_export_values_is_off_unless_asked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``AKLR_EXPORT_VALUES=1`` asks the recorder for the index tensors' values."""
        assert not RuntimeEnv().is_export_values_enabled
        monkeypatch.setenv(ENV_EXPORT_VALUES, "1")
        assert RuntimeEnv().is_export_values_enabled
