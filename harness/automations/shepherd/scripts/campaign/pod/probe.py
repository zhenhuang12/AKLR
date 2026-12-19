"""Report what a target of a node can reach, run where its campaign would run: probe.py REPORT MARKER PATH...

The report holds names and digests, never a value of the environment. It leaves a process named MARKER in a
session of its own, which the target's reaper must end. Each PATH is one the target must not be able to read.
"""

import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

COUNT_SECONDS = 300
MODEL_SECONDS = 30


def read_status():
    with open("/proc/self/status") as status:
        return dict(line.rstrip("\n").split(":\t", 1) for line in status if ":\t" in line)


def is_readable(path):
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            with open(path, "rb") as file:
                file.read(1)
    except OSError:
        return False
    return True


def count_gpus():
    try:
        counted = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
            capture_output=True,
            text=True,
            timeout=COUNT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, type(error).__name__
    if counted.returncode != 0:
        return None, counted.stderr.strip().splitlines()[-1:] or ["torch failed"]
    return int(counted.stdout.split()[-1]), None


def ask_model():
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "")
    token = os.environ.get("ANTHROPIC_API_KEY", "")
    body = {"model": os.environ["MODEL"], "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 1}
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(body).encode(),
        headers={
            "x-api-key": token,
            "Ocp-Apim-Subscription-Key": token,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=MODEL_SECONDS) as response:
            return response.status, False, None
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("X-Shepherd-Forwarder") == "refused", None
    except (OSError, ValueError) as error:
        return None, False, type(error).__name__


def main(argv):
    report_path, marker, *forbidden = argv
    subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3600)", marker],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    status = read_status()
    gpus, gpu_error = count_gpus()
    model_status, model_refused, model_error = ask_model()
    report = {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "groups": os.getgroups(),
        "no_new_privs": status.get("NoNewPrivs") == "1",
        "capabilities": status.get("CapEff"),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "environment": sorted(os.environ),
        "model_url": os.environ.get("ANTHROPIC_BASE_URL"),
        "model_key_sha256": hashlib.sha256(os.environ.get("ANTHROPIC_API_KEY", "").encode()).hexdigest(),
        "model_status": model_status,
        "model_refused": model_refused,
        "model_error": model_error,
        "readable": [path for path in forbidden if is_readable(path)],
        "gpus": gpus,
        "gpu_error": gpu_error,
    }
    with open(report_path, "w") as report_file:
        json.dump(report, report_file)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
