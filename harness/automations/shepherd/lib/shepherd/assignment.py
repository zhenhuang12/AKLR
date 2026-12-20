# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a worker script reads to know its work: the assignment and this job's targets.

The worker template writes the file and points ``SHEPHERD_ASSIGNMENT_FILE`` at it. Standard library only.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

ASSIGNMENT_FILE = "SHEPHERD_ASSIGNMENT_FILE"


@dataclass(frozen=True)
class Mine:
    assignment: dict
    job: str
    targets: list[str]


def load() -> Mine:
    path = os.environ.get(ASSIGNMENT_FILE)
    if not path:
        raise RuntimeError(f"{ASSIGNMENT_FILE} is not set: run the script through the worker template")
    with open(path) as f:
        data = json.load(f)
    return Mine(assignment=data["assignment"], job=data["job"], targets=list(data["targets"]))
