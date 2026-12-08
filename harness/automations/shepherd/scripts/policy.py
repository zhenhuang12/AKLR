"""RESOURCES.md: the front matter every part reads. The shared keys are read here; a playbook reads its own
keys from self.config in its own code."""

import os
import re
from pathlib import Path


def read(path):
    import yaml

    manual = Path(path).read_text(encoding="utf-8")
    if not manual.startswith("---\n") or "\n---\n" not in manual:
        raise ValueError(f"{path} has no front matter")
    return yaml.safe_load(manual.split("\n---\n")[0])


class Policy:
    def __init__(self, config):
        self.config = config
        self.repository = os.environ["GITHUB_REPOSITORY"]
        self.run = os.environ["GITHUB_RUN_ID"]
        if not re.fullmatch(r"[0-9]+", self.run):
            raise ValueError("GITHUB_RUN_ID is not a run's number")
        self.state = Path(config["execution"]["state_dir"])
        self.work = Path(config["execution"]["work_dir"])
        self.doctor = config["doctor"]
        self.doctor_retries = config["limits"]["doctor_retries"]
