"""answers.schema.json: the names an agent's answers may use, read off the checker so that no other program lists them.

make_schema.py            write it
make_schema.py --check    fail when it is not what the checker says
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "check"))
import check  # noqa: E402

SAID = {
    "schema": "aklr-discovery/1",
    "common": list(check.COMMON),
    "verdicts": {name: list(needs) for name, needs in check.VERDICTS.items()},
    "takeable": list(check.TAKEABLE),
    "listed": list(check.LISTED),
    "after_wiring": list(check.AFTER_WIRING),
    "dispatch": ["suggest", "hold"],
    "holds": check.HOLDS,
    "reservations": check.RESERVATIONS,
}

if __name__ == "__main__":
    text = json.dumps(SAID, ensure_ascii=False, indent=1) + "\n"
    path = HERE / "answers.schema.json"
    if "--check" in sys.argv[1:]:
        sys.exit(
            0
            if path.is_file() and path.read_text() == text
            else "answers.schema.json is not what the checker says"
        )
    path.write_text(text)
