import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
PROFILER_SCRIPTS_DIR = REPOSITORY_ROOT / "harness/skills/analyze-workload-profile/scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign.execute import (
    POD_DIR,
    REPORT_REPLY,
    START_REPLY,
    UPLOAD_REPLY,
    build_output_report_command,
    build_upload_command,
    filter_archive_member,
    wait_for_campaign,
    wrap_pod_command,
)
from safe import client, ssh
from safe import config as safe_config

from workload.pod.run_workload import OUTPUT_MAX_BYTES, WORKLOAD_ARTIFACT_FILES

WORKER_UID = "65534"
INPUT_FILES = ("spec.json", "execution.json", "container.env")
CHECKED_FILES = (*INPUT_FILES, "pod_spec.json")
REQUIRED_OUTPUTS = ("result.json", "log_tail.txt")
POD_SCRIPTS = (
    (SCRIPTS_DIR / "workload/pod", "scripts/workload/pod"),
    (SCRIPTS_DIR / "campaign/pod/reap.py", "scripts/campaign/pod/reap.py"),
    (SCRIPTS_DIR / "campaign/pod/read_output.py", "scripts/campaign/pod/read_output.py"),
    (PROFILER_SCRIPTS_DIR, "scripts/profiler"),
)


def log_message(text, to_stdout=False):
    ssh.log_message(text, to_stdout, "execute.py")


def collect_workload_inputs(checked):
    if checked.is_symlink() or not checked.is_dir():
        raise ValueError(f"{checked} is not the checked workload's directory")
    names = {entry.name for entry in checked.iterdir()}
    unexpected = sorted(names - set(CHECKED_FILES))
    if unexpected:
        raise ValueError(
            f"{checked} has what manager.py check did not write this run: {', '.join(unexpected)}"
        )
    for name in CHECKED_FILES:
        path = checked / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{checked}: {name} is not a regular file")
    return list(INPUT_FILES)


def build_upload_archive(checked, files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for source, name in POD_SCRIPTS:
            archive.add(source, name, filter=filter_archive_member)
        for name in files:
            archive.add(checked / name, f"campaign/{name}", filter=filter_archive_member)
    return buffer.getvalue()


def build_start_command():
    return wrap_pod_command(
        "exec 9>> lock || exit 92\n"
        "flock -n 9 && [ ! -e started ] || { echo launched-before; exit 0; }\n"
        ": > started || exit 93\n"
        "setsid bash -c 'bash scripts/workload/pod/run.sh 9>&-; echo $? > exit_code.tmp;"
        " mv -f exit_code.tmp exit_code' < /dev/null > run.log 2>&1 &\n"
        "echo launched\n"
    )


def output_validation_error(path, name):
    if path.is_symlink() or not path.is_file():
        return "did not come back as a regular file"
    if path.stat().st_size > OUTPUT_MAX_BYTES:
        return f"is larger than {OUTPUT_MAX_BYTES} bytes"
    if name.endswith(".json"):
        try:
            document = json.loads(path.read_bytes())
        except ValueError:
            return "is not JSON"
        if name == "result.json" and not isinstance(document, dict):
            return "is not a JSON object"
    return None


def download_workload_outputs(ssh_client, available_outputs, output_dir, work_dir, succeeded):
    problems, staging = [], work_dir / "fetched"
    staging.mkdir()
    for name in WORKLOAD_ARTIFACT_FILES:
        if name not in available_outputs:
            continue
        local_path = staging / name
        ssh_client.download_file(f"{POD_DIR}/campaign/out/{name}", local_path)
        problem = output_validation_error(local_path, name)
        if problem:
            problems.append(f"out/{name} {problem}")
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        os.replace(local_path, output_dir / name)
    missing = [name for name in REQUIRED_OUTPUTS if not (output_dir / name).is_file()]
    if succeeded and missing:
        problems.append(f"the workload ended 0 but out/ lacks {', '.join(missing)}")
    return problems


def run_remote_workload(ssh_client, pod_id, archive, output_dir, work_dir):
    state = ssh_client.run_command("uploading the workload", build_upload_command(), UPLOAD_REPLY, archive)
    state = state["state"].decode()
    if state != "launched-before":
        state = ssh_client.run_command("starting the workload", build_start_command(), START_REPLY)
        state = state["state"].decode()
    log_message(f"workload in {POD_DIR} of pod {pod_id}: {state}", to_stdout=True)
    exit_code, problems = wait_for_campaign(ssh_client), []
    if exit_code is None:
        exit_code = 1
        problems.append(
            "the workload's worker in the pod ended without an exit code; it is not started again"
        )
    else:
        log_message(f"the workload ended, exit {exit_code}", to_stdout=True)
    report = ssh_client.run_command(
        "listing the outputs", build_output_report_command(list(WORKLOAD_ARTIFACT_FILES)), REPORT_REPLY
    )
    uid = report["uid"].decode(errors="replace")
    available_outputs = set(report["outputs"].decode(errors="replace").splitlines())
    if uid == WORKER_UID:
        log_message(f"{POD_DIR}/uid: the workload ran as uid {WORKER_UID}", to_stdout=True)
    else:
        problems.append(f"{POD_DIR}/uid is not {WORKER_UID}: the workload did not run as uid {WORKER_UID}")
    try:
        problems += download_workload_outputs(
            ssh_client, available_outputs, output_dir, work_dir, exit_code == 0
        )
    except client.SafeRequestError as error:
        problems.append(str(error))
    return exit_code, problems


def execute_workload(args, environ):
    config = safe_config.read_config(args.config)
    workload_id, workload_name = ssh.workload_identity_from_env(environ)
    runner_temp = environ.get("RUNNER_TEMP", "")
    if not runner_temp or not Path(runner_temp).is_dir():
        raise ValueError("RUNNER_TEMP is not a directory")
    checked = Path(runner_temp) / "campaign"
    archive = build_upload_archive(checked, collect_workload_inputs(checked))
    api_client = client.SafeClient(config, environ)
    work_dir = Path(tempfile.mkdtemp(prefix="shepherd-ssh-", dir=runner_temp))
    exit_code, problems = 1, []
    try:
        with ssh.open_pod_session(api_client, config, environ, workload_id, workload_name, work_dir) as (
            ssh_client,
            pod_id,
        ):
            exit_code, problems = run_remote_workload(ssh_client, pod_id, archive, checked / "out", work_dir)
    except client.SafeRequestError as error:
        problems.append(f"refused: {error}")
        exit_code = exit_code or 1
    except ssh.RunnerInterrupted as stop:
        exit_code, problems = 128 + stop.signum, [*problems, f"stopped by {stop}"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    for problem in problems:
        log_message(problem)
    return exit_code or (1 if problems else 0)


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(
        description="Run one attempt's inference workload stage in its SaFE pod."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return execute_workload(args, environ)
    except (OSError, ValueError, KeyError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
