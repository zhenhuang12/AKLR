"""Read playbook configuration and recognize historical direct SaFE records."""

import json
import re
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"
JSON_BLOCK_PATTERN = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Resource configuration"
RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
WORKLOAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def workload_name(run_id, attempt):
    return f"shepherd-{run_id}-{attempt}"


def read_json_block(path, section=None):
    return parse_json_block(Path(path).read_text(encoding="utf-8"), section, path)


def parse_json_block(page, section, path="playbook"):
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    match = JSON_BLOCK_PATTERN.search(page)
    if not match:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(match.group(1))
