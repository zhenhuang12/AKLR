# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform.env import (
    DEFAULT_MIN_SPEEDUP,
    DEFAULT_SOFT_MIN_SPEEDUP,
    ENV_DISABLE,
    ENV_EXPORT_VALUES,
    ENV_SOFT_MIN_SPEEDUP,
    RuntimeEnv,
)


class TestRuntimeEnv:
    """The ``AKLR_*`` variables parsed; a bad value is a ``ValueError``."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AKLR_EXPORT", "2"),
            ("AKLR_EXPORT_VALUES", "yes"),
            ("AKLR_EXPORT_VALUES_OF", "topk_indices"),
            ("AKLR_EXPORT_VALUES_MAX_BYTES", "many"),
            ("AKLR_EXPORT_VALUES_MAX_BYTES", "-1"),
            ("AKLR_SGLANG_EAGER_DECODE", "yes"),
            ("AKLR_MIN_SPEEDUP", "abc"),
            ("AKLR_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "abc"),
            ("AKLR_SOFT_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "1.06"),
        ],
    )
    def test_bad_value_raises(self, monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
        """``RuntimeEnv()`` raises ``ValueError`` naming the variable."""
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            RuntimeEnv()

    def test_the_soft_minimum_speedup_is_three_percent_unless_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``AKLR_SOFT_MIN_SPEEDUP`` is validation's Soft Entry, at most its Hard Entry."""
        assert (DEFAULT_SOFT_MIN_SPEEDUP, DEFAULT_MIN_SPEEDUP) == (1.03, 1.05)
        assert RuntimeEnv().soft_min_speedup == 1.03
        monkeypatch.setenv(ENV_SOFT_MIN_SPEEDUP, "1.01")
        assert RuntimeEnv().soft_min_speedup == 1.01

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

    def test_export_values_of_names_tensors_by_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``AKLR_EXPORT_VALUES_OF=<contract id>:<tensor>,...`` adds tensors to the ones recorded."""
        assert RuntimeEnv().export_value_names == {}
        monkeypatch.setenv("AKLR_EXPORT_VALUES_OF", "a@1.0:q, a@1.0:kv ,b@2.0:ids")
        assert RuntimeEnv().export_value_names == {
            "a@1.0": frozenset({"q", "kv"}),
            "b@2.0": frozenset({"ids"}),
        }

    def test_export_values_max_bytes_bounds_the_value_files(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert RuntimeEnv().export_values_max_bytes == 4 * 2**30
        monkeypatch.setenv("AKLR_EXPORT_VALUES_MAX_BYTES", "1000")
        assert RuntimeEnv().export_values_max_bytes == 1000

    def test_sglang_eager_decode_is_off_unless_asked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``AKLR_SGLANG_EAGER_DECODE=1`` asks the sglang plugin for a decode step without graphs."""
        assert not RuntimeEnv().is_sglang_eager_decode
        monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
        assert RuntimeEnv().is_sglang_eager_decode
