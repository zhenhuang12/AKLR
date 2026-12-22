"""A version of AKLR to measure: a commit of the request's branch and what a round adds to it."""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

# What prepare.py leaves for the other jobs: state.json, the image and the files of the new kernels.
PREPARED = Path("prepared")
CANDIDATES = PREPARED / "candidates"
# The checkout of the accumulated version. Its benchmarks measure, so that every round uses the same ones.
VERSION = Path("version")
# On the request's branch only. AKLR dispatches a kernel only by its measurements, which main gets from CI alone.
MEASURED = Path("measured/schemas")
SETTINGS = Path("measured/settings.json")
PATCH = Path("results/commit.patch")


class StepFailed(RuntimeError):
    """A check or a program did not pass on the version."""


@dataclass(frozen=True)
class Candidate:
    """A kernel that a run delivered. Without a file of its own in the run, it only measures a committed kernel."""

    run: int
    path: str

    @property
    def name(self):
        return self.path.split("/impls/")[-1].removesuffix(".json")

    @property
    def op(self):
        return self.path.split("/impls/")[0]

    def file(self, kind):
        """Its schema in the artifact `kernels` or, with the measurements, `measured`."""
        return CANDIDATES / str(self.run) / kind / self.path


@dataclass(frozen=True)
class Version:
    commit: str
    kernels: tuple = ()
    # Files without a kernel that WorkloadCli.export_schemas left in VERSION. They do not change what AKLR serves.
    schemas: tuple = ()
    # {"arguments" | "env": {name: value}}, on top of the ones that the commit has.
    settings: dict = field(default_factory=dict)

    def has(self, path):
        """Whether its commit has the path."""
        command = ["git", "cat-file", "-e", f"{self.commit}:{path}"]
        return subprocess.run(command, capture_output=True).returncode == 0

    def with_kernels(self, kernels):
        return replace(self, kernels=(*self.kernels, *kernels))

    def with_schemas(self, schemas):
        return replace(self, schemas=(*self.schemas, *schemas))

    def with_setting(self, setting):
        return replace(self, settings=merge_settings(self.settings, setting))

    def create(self, directory, confirm=()):
        """Check the version out below the directory. Returns the file that `python3 -m workload` reads.

        `confirm` names the kernels without which a measurement is invalid. grant.json, beside the file, has the
        settings of the version.
        """
        checkout = directory / "checkout"
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", ".", checkout], check=True)
        subprocess.run(["git", "-C", checkout, "checkout", "-q", "--detach", self.commit], check=True)
        for kernel in self.kernels:
            copy_if_present(kernel.file("kernels"), checkout / kernel.path)
            copy_if_present(kernel.file("measured"), checkout / MEASURED / kernel.path)
        for schema in self.schemas:
            copy_if_present(VERSION / schema, checkout / schema)
        settings_file = checkout / SETTINGS
        kept = json.loads(settings_file.read_text()) if settings_file.is_file() else {}
        settings = merge_settings(kept, self.settings)
        if self.settings:
            settings_file.parent.mkdir(exist_ok=True)
            settings_file.write_text(json.dumps(settings, indent=2) + "\n")
        # The scenario checked the authorization when each setting was requested.
        (directory / "grant.json").write_text(json.dumps(settings))
        version = {
            "checkout": "checkout",
            "new_kernels": [kernel.path for kernel in confirm],
            "overrides": {name: value for values in settings.values() for name, value in values.items()},
        }
        if (checkout / MEASURED).is_dir():
            version["measured"] = f"checkout/{MEASURED}"
        file = directory / "version.json"
        file.write_text(json.dumps(version))
        return file


def merge_settings(*settings):
    merged = {}
    for sections in settings:
        for section, values in sections.items():
            merged.setdefault(section, {}).update(values)
    return merged


def save_patch(checkout, added=(".",), base="HEAD"):
    """Save how what is staged in the checkout and the added files differ from the base, for commit_version.sh."""
    subprocess.run(["git", "-C", checkout, "add", *added], check=True)
    command = ["git", "-C", checkout, "diff", "--cached", "--binary", "--no-renames", base]
    PATCH.parent.mkdir(exist_ok=True)
    PATCH.write_bytes(subprocess.run(command, check=True, capture_output=True).stdout)


def run_in_version(name, module, *arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    done = subprocess.run(command, cwd=VERSION, stderr=subprocess.PIPE, text=True)
    print(done.stderr, file=sys.stderr, flush=True)
    if done.returncode:
        raise StepFailed(f"{name} ended with {done.returncode}: {done.stderr.strip()[-300:]}")


def copy_if_present(source, target):
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
