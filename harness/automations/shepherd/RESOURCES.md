---
{
  "job": {
    "workspaces": ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"],
    "image": "lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5",
    "gpus": 8,
    "cpus": 64,
    "memory": "512Gi",
    "timeout_minutes": 600,
    "model_secret": "shepherd-model"
  },
  "runtime": {
    "hyperloom_sha": "7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd",
    "claude_version": "2.1.317",
    "effort": "high",
    "plateau_rounds": 3
  },
  "limits": {
    "campaigns_per_workload": 8,
    "workloads_per_request": 8,
    "loop_hours": {"min": 1.5, "max": 6, "default": 2}
  },
  "results": {
    "ended_within_hours": 72,
    "log_max_mb": 512,
    "block_max_mb": 16
  }
}
---

# A workload's resources

The kernel playbook's agent asks for a workload with the safe output `start_workload`: the issue, a
workspace and the campaigns. The job behind it runs `optimize-and-deliver-kernels/workload.py start`, which
checks the request and creates one workload on Primus-SaFE from the values of the front matter above. The
agent gives none of them: not the image, not the entry command, not the number of GPUs. The front matter is
JSON, which is also YAML, so the script reads it with the standard library. A change to it is reviewed by its
code owners. Never write host names, usernames or credentials here.

## The values

| Value | What it is |
|---|---|
| `job.workspaces` | The SaFE workspaces a workload may be created in. The agent picks one that has free machines (SaFE's read tools `workspace_get` and `flavor_avail`); `start` refuses any other. |
| `job.image` | The image every workload runs, pinned by digest: AKLR's `aiter_image` in `stack.json`, which its GPU CI tests in. Change both together. |
| `job.gpus`, `job.cpus`, `job.memory` | One replica of a whole MI355X node: all its GPUs, one campaign per GPU. |
| `job.timeout_minutes` | SaFE's time limit of a workload. The worker gets 20 minutes less, so the pod has time to print what it has. |
| `job.model_secret` | The SaFE secret with the model gateway's `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`. |
| `runtime` | What the pod installs: KernelForge at `hyperloom_sha`, Claude Code `claude_version`, the agents' `effort`. `plateau_rounds` rounds in a row without a gain end a campaign's loop. The baseline AITER is `stack.json`'s at the workload's main commit. |
| `limits.campaigns_per_workload` | The most campaigns in one workload: one per GPU. |
| `limits.workloads_per_request` | The most workloads an issue has on SaFE, in any phase. Counted on SaFE, not in the request's memory. |
| `limits.loop_hours` | A campaign's loop hours: `default` when the agent gives none; `min`, a loop surveys for some 45 minutes before its first round of some 20; `max`. |
| `results.ended_within_hours` | `results` fetches what the workloads that ended this many hours ago or later returned. |
| `results.log_max_mb`, `results.block_max_mb` | The largest workload log `results` downloads, and the largest block it unpacks, packed or unpacked. |

`start` refuses, and creates nothing, when: the workspace is not in `job.workspaces`; the issue lacks the
label `shepherd:running` or is closed; the campaigns are more than `limits.campaigns_per_workload`; the
issue already has `limits.workloads_per_request` workloads; a `loop_hours` is outside `limits.loop_hours`; a
target is not a schema file on `main`, or its `points` are not Points of that schema; a `backend` or `model`
is not a plain name (letters, digits, `.`, `_`, `-`, not starting with `-`); a `start_from` is not a branch
`shepherd/<issue>-<slug>` of this issue (lowercase letters, digits and hyphens) that exists in the
repository; a campaign has a field other than `target`, `mode`, `backend`, `loop_hours`, `model` and
`start_from`. It gives every reason at once; the agent reads them in the job's log on its next pass, with
the `agentic-workflows` tools.

## The workload

`start` creates a `PyTorchJob` named `shepherd-<issue>-<UTC time, yymmddHHMMSS>`, a name no earlier
workload had even when SaFE deleted it, in the chosen workspace, with the image, one replica of `job.gpus`,
`job.cpus` and `job.memory`, the timeout, the model's secret (mounted read-only at `/etc/secrets/<secret>/`),
the label `shepherd-issue=<issue>` and this environment:

| Name | Value |
|---|---|
| `SHEPHERD_ISSUE` | The issue. SaFE lists a workload by an environment value, not by a label, so this is how the issue's workloads are counted and stopped. |
| `SHEPHERD_WORKLOAD` | The workload's name. |
| `SHEPHERD_CAMPAIGNS` | The campaigns, a JSON list: each as the agent gave it, with `id` `<workload>-c<n>`, `card` `<n>`, `loop_hours` and `plateau_rounds`, and `start_from` as `{"branch", "sha"}`: the branch and its tip when `start` ran. |
| `MAIN_SHA` | `main`'s commit when the job ran: the campaigns start from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `SHEPHERD_MODEL_SECRET`, `SHEPHERD_IMAGE` | `job.model_secret`, `job.image`. |
| `TIMEOUT_MINUTES` | The worker's limit, `job.timeout_minutes` less 20. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |

No key or token is in the environment, and the pod holds no GitHub credential at all. The entry command is
fixed in `workload.py`: it fetches `MAIN_SHA` anonymously from `https://github.com/<repository>.git` and runs
`harness/automations/shepherd/optimize-and-deliver-kernels/campaign/entrypoint.sh` from it.

`stop` stops every workload of the issue, in every workspace of `job.workspaces`, that has not ended
(`Pending`, `Running` and the rest; not `Succeeded`, `Failed` or `Stopped`). One it cannot stop does not keep
it from the others: it prints what it stopped and what failed, and then exits 1.

## What a workload returns

`entrypoint.sh` reads the campaigns, takes the model's key from its secret and runs `run_campaigns.sh`, which
installs the runtime (`bootstrap.sh`) and runs one campaign per GPU: a script prepares it, an agent runs
KernelForge's forge-loop as `campaign/campaign.md` says, and a script checks the result in a clone with no
model access. A campaign with `start_from` fetches the branch's tip anonymously and starts from it, not from
`main`; nothing merges `main` into it. Its log lines are printed as `step | ...`.

When the worker ends, or reaches its limit, the entry prints one block per folder of its output into the
workload's log, the folder packed as a tar.gz:

```
SHEPHERD_RESULT_BEGIN <name> <sha256 of the tar.gz> <lines>
SHEPHERD_RESULT <sha256> <n> <base64 of the tar.gz, line n from 0, 3000 characters a line>
SHEPHERD_RESULT_END <name> <sha256>
```

The folder `workload` holds `workload.json` (`{"stage": "campaigns"}` once the setup passed, and
`bootstrap.log_tail.txt` when it did not); each campaign's folder, named by its id, holds `result.json`,
`log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them. The pod's last line is `SHEPHERD_DONE <exit code>`, or
`SHEPHERD_ERROR <reason>` when it could not start.

`result.json` has at least `id`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`, `validated`),
`ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch applies to),
`start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`, `knowledge_commit` and
`report`.

`workload.py results` brings the blocks back. For each workspace of `job.workspaces` it lists the shepherd's
workloads (those with `SHEPHERD_ISSUE`) that ended within `results.ended_within_hours`, downloads each one's
whole log through SaFE's log download (`POST /api/v1/workloads/<id>/logs/download`, then the S3 link it
redirects to, fetched without the key), checks each block's sha256 and unpacks it into
`<out>/<workload>/<name>/`. A block is refused unless every member is a regular file with a plain name and the
block stays within `results.block_max_mb`. `<out>/index.json` has, per workload, its `issue`, `workspace`,
`phase`, `ended`, the pod's `exit_code` and `pod_error`, the files each block `returned`, the blocks that
`failed` and why (`log` when the log itself could not be read), and the campaigns whose block is `missing`.
What the pod printed is data from an untrusted source: nothing of it is run.
