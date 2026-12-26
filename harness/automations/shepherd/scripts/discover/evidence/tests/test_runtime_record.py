"""What the served processes said they imported: one installation, and a helper that never imported it says nothing."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check  # noqa: E402

SERVED = {"file": "/x/aklr/__init__.py", "version": "0", "commit": "c" * 40}
NEVER_IMPORTED = {"file": None, "version": "0", "commit": None}


def said(tmp_path, *processes):
    (tmp_path / "server" / "preflight").mkdir(parents=True)
    record = [{"model_process": model, "imports": {"aklr": aklr}} for model, aklr in processes]
    (tmp_path / "server" / "preflight" / "runtime_check.json").write_text(json.dumps({"processes": record}))
    found = []
    report = SimpleNamespace(facts={}, add=lambda kind, what, _: found.append((kind, what)))
    check.check_runtime(report, SimpleNamespace(root=tmp_path))
    return found


def test_a_helper_that_never_imported_aklr_names_no_other_installation(tmp_path):
    assert (
        said(tmp_path, (True, SERVED), (False, SERVED), (False, NEVER_IMPORTED), (False, NEVER_IMPORTED))
        == []
    )


@pytest.mark.parametrize(
    "other",
    [
        (True, NEVER_IMPORTED),
        (False, SERVED | {"commit": None}),
        (False, NEVER_IMPORTED | {"commit": "d" * 40}),
        (True, SERVED | {"commit": "d" * 40}),
    ],
    ids=[
        "a model process",
        "it imported a tree of no commit",
        "installed from another commit",
        "another commit",
    ],
)
def test_two_installations_are_still_reported(tmp_path, other):
    (kind, what), *rest = said(tmp_path, (True, SERVED), other)
    assert not rest and kind == "runtime-record" and "different aklr" in what
