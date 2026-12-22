"""GitHub: the API of one repository, and Markdown for its comments."""

import io
import json
import subprocess
import time
import zipfile

# The account of a workflow's own token.
BOT = "github-actions[bot]"
DOWNLOAD_ATTEMPTS = 3
RETRY_SECONDS = 5
MAX_CODE_LENGTH = 300


class GitHubError(Exception):
    """A failed call, with GitHub's reason."""


class Repository:
    """Calls the API through `gh`. Paths are relative to the repository, like `commits/main`."""

    def __init__(self, name):
        self.name = name

    def get(self, path):
        return self._call(path)

    def list(self, path, key=None):
        """Every item of a paginated list. `key` names the list in an object page, like `workflow_runs`."""
        pages = self._call("--paginate", "--slurp", path)
        return [item for page in pages for item in (page[key] if key else page)]

    def send(self, method, path, body):
        return self._call("--method", method, "--input", "-", path, body=body)

    def list_artifacts(self, run_id):
        """The artifacts of every attempt of the run."""
        return self.list(f"actions/runs/{run_id}/artifacts?per_page=100", "artifacts")

    def download_artifact(self, artifact, directory):
        """Extract an artifact that `list_artifacts` returned into the directory."""
        path = f"actions/artifacts/{artifact['id']}/zip"
        try:
            with zipfile.ZipFile(io.BytesIO(self._download(path))) as archive:
                archive.extractall(directory)
        except (GitHubError, zipfile.BadZipFile) as error:
            raise GitHubError(f"{artifact['name']}: {error}") from error

    def _download(self, path):
        for attempts_left in reversed(range(DOWNLOAD_ATTEMPTS)):
            try:
                return self._run_gh(path)
            except GitHubError as error:
                is_gone = "HTTP 404" in str(error) or "HTTP 410" in str(error)
                if is_gone or not attempts_left:
                    raise
            time.sleep(RETRY_SECONDS)

    def _call(self, *arguments, body=None):
        return json.loads(self._run_gh(*arguments, body=body) or "null")

    def _run_gh(self, *arguments, body=None):
        *options, path = arguments
        command = ["gh", "api", *options, f"repos/{self.name}/{path}"]
        done = subprocess.run(command, input=json.dumps(body).encode(), capture_output=True)
        if done.returncode != 0:
            raise GitHubError(done.stderr.decode().strip())
        return done.stdout


def as_code(text):
    """Text of an agent or a script as one line of code, in which no mention, link or markup takes effect."""
    if not text:
        return "-"
    line = " ".join(str(text).split()).replace("`", "'").replace("|", "/")
    return f"`{line[:MAX_CODE_LENGTH]}`"


def table_lines(rows):
    """A table of rows that have the same headings."""
    headings = list(rows[0])
    lines = [headings, ["---"] * len(headings), *(row.values() for row in rows)]
    return [f"| {' | '.join(map(str, cells))} |" for cells in lines]
