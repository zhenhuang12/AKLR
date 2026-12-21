import re

WORKFLOW = "kernel-campaign.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
# A run's title: `campaign #<issue> <target slug>`.
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) ([a-z0-9]+(?:-[a-z0-9]+)*)")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")


class RunStateError(RuntimeError):
    pass


def is_strict_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def issue_number_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.fullmatch(run.get("display_title") or "")
    return match.group(1) if match else None


def slug_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.fullmatch(run.get("display_title") or "")
    return match.group(2) if match else None


def is_main_dispatch(run, repository):
    head = run.get("head_repository")
    return (
        run.get("event") == "workflow_dispatch"
        and run.get("head_branch") == "main"
        and isinstance(head, dict)
        and head.get("full_name") == repository
    )


def fetch_request_run(client, run_id, issue, *, minimum_attempt=1):
    run = client.request("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if run.get("id") != int(run_id) or not isinstance(path, str) or path.split("@", 1)[0] != WORKFLOW_PATH:
        raise RunStateError(f"run {run_id} is not a run of {WORKFLOW}")
    if not is_main_dispatch(run, client.repository):
        raise RunStateError(f"run {run_id} is not a dispatched run of main in {client.repository}")
    if issue is not None and issue_number_from_title(run) != issue:
        raise RunStateError(f"run {run_id} is not a campaign of issue {issue}: {run.get('display_title')!r}")
    attempt = run.get("run_attempt")
    if not is_strict_integer(attempt) or attempt < minimum_attempt:
        raise RunStateError(f"run {run_id} is at attempt {attempt!r}, before {minimum_attempt}")
    return run
