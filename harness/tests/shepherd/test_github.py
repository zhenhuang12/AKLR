"""Reading from GitHub, with a `gh` that fails as often as a test asks."""

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common import github
from common.github import GitHubError, Repository


def zipped(name, text):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr(name, text)
    return archive.getvalue()


@pytest.mark.parametrize("failures, body, error", [(2, None, None), (4, None, "HTTP 502"), (0, b"x", "zip")])
def test_a_download_is_tried_again_before_it_fails(monkeypatch, tmp_path, failures, body, error):
    answers = [subprocess.CompletedProcess([], 1, b"", b"HTTP 502")] * failures
    answers.append(subprocess.CompletedProcess([], 0, body or zipped("a.json", "{}"), b""))
    monkeypatch.setattr(github, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.setattr(github.subprocess, "run", lambda *args, **options: answers.pop(0))
    artifact = {"id": 1, "name": "snapshot-0-1-1"}
    if error:
        with pytest.raises(GitHubError, match=f"snapshot-0-1-1: .*{error}"):
            Repository("o/r").download_artifact(artifact, tmp_path)
    else:
        Repository("o/r").download_artifact(artifact, tmp_path)
        assert (tmp_path / "a.json").read_text() == "{}"


def test_an_artifact_that_is_gone_is_not_tried_again(monkeypatch, tmp_path):
    answers = [subprocess.CompletedProcess([], 1, b"", b"gh: Not Found (HTTP 404)")]
    monkeypatch.setattr(github.subprocess, "run", lambda *args, **options: answers.pop(0))
    with pytest.raises(GitHubError, match="404"):
        Repository("o/r").download_artifact({"id": 1, "name": "snapshot-0-1-1"}, tmp_path)


def test_a_read_is_tried_again_and_a_change_is_not(monkeypatch):
    unavailable = subprocess.CompletedProcess([], 1, b"", b"gh: No server is available (HTTP 503)")
    answers = [unavailable, subprocess.CompletedProcess([], 0, b'{"state": "open"}', b""), unavailable]
    monkeypatch.setattr(github, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.setattr(github.subprocess, "run", lambda *args, **options: answers.pop(0))
    assert Repository("o/r").get("issues/1") == {"state": "open"}
    with pytest.raises(GitHubError, match="503"):
        Repository("o/r").send("POST", "issues/1/comments", {"body": "x"})
    assert not answers
