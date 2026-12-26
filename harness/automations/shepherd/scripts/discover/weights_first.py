"""On the machine, before anything is served: where the preflight could not see the weight cache, look for the weights
here, and sample only where the look ends with 0. <record> gets what the look ended with.

    python3 weights_first.py <record> <the look, as a JSON list> <the sampling, as a JSON list>
"""

import json
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    record, look, sampling = sys.argv[1:] if argv is None else argv
    try:
        code = subprocess.run(json.loads(look)).returncode
    except OSError as error:
        print(f"the look for the weights could not be started: {error}", flush=True)
        code = 2
    Path(record).write_text(json.dumps({"exit": code}))
    if code:
        return 1
    return subprocess.run(json.loads(sampling)).returncode


if __name__ == "__main__":
    sys.exit(main())
