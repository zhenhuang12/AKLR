"""What the demo command says before it does anything. It needs neither torch nor the other parts of discover; the whole
path is in test_discover_chain.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.demo import __main__ as demo  # noqa: E402


@pytest.mark.parametrize(
    "listed, name, said",
    [
        ("MODULES", "no_such_module", "the Python module no_such_module"),
        ("PARTS", "no_such_part.py", "no_such_part.py of discover"),
    ],
)
def test_what_is_missing_is_named_before_anything_is_written(tmp_path, monkeypatch, listed, name, said):
    monkeypatch.setattr(demo, listed, (name,))
    with pytest.raises(SystemExit) as stop:
        demo.main(["--out", str(tmp_path / "demo")])
    assert said in str(stop.value)
    assert not (tmp_path / "demo").exists()
