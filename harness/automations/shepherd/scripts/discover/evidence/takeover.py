"""The module name of a source file."""

import re


def dotted(rel):
    return re.sub(r"(/__init__)?\.py$", "", rel).replace("/", ".")
