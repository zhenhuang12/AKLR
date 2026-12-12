"""The shepherd's Primus-SaFE configuration, read from workflows/shared/safe-mcp.md: the origin of SaFE's
API, from the url its frontmatter gives the primus-safe MCP server, and the pods' resources, the json
block of its section "Resource configuration".

Standard library only, so a script run with python -I can import it from this directory.
"""

import itertools
import json
import re
import urllib.parse
from pathlib import Path

CONFIG = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Resource configuration"
HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
URL = re.compile(r"[A-Za-z0-9._~:/%-]+")


def json_block(path, section=None):
    """The first json block of the page, or of its section."""
    page = Path(path).read_text(encoding="utf-8")
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    found = CONFIG.search(page)
    if not found:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(found.group(1))


def safe_origin(path):
    """The https origin of mcp-servers.primus-safe.url, in the frontmatter laid out as safe-mcp.md has it."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    head = lines[1 : lines.index("---", 1)] if lines[0] == "---" and "---" in lines[1:] else []
    where = f"{path}: the frontmatter's mcp-servers.primus-safe.url"
    if head.count("mcp-servers:") != 1 or head.count("  primus-safe:") != 1:
        raise ValueError(f"{where}: no single 'mcp-servers:' and '  primus-safe:' lines")
    start = head.index("  primus-safe:")
    if start == 0 or head[start - 1] != "mcp-servers:":
        raise ValueError(f"{where}: '  primus-safe:' is not the line after 'mcp-servers:'")
    server = itertools.takewhile(lambda line: line.startswith("    "), head[start + 1 :])
    rows = [line for line in server if line.startswith("    url: ")]
    if len(rows) != 1 or [line for line in head if line.lstrip().startswith("url:")] != rows:
        raise ValueError(f"{where}: not the one url row of the frontmatter, '    url: <url>'")
    url = rows[0].removeprefix("    url: ")
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    plain = URL.fullmatch(url) and HOST.fullmatch(host)
    if not plain or parts.scheme != "https" or parts.netloc.lower() != host:
        raise ValueError(f"{where} is not a plain https://<host>/<path>")
    return f"https://{host}"


def read_resources(path):
    """The page's resource configuration, with `url` the origin of Primus-SaFE's API."""
    url = safe_origin(path)
    resources = json_block(path, SECTION)
    if not isinstance(resources, dict) or "url" in resources:
        raise ValueError(f"{path}: {SECTION} is not an object without a url")
    return {**resources, "url": url}
