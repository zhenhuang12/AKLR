---
{
  "runner": {
    "url": "https://global.primus-safe.amd.com",
    "workspaces": ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"],
    "kind": "PyTorchJob",
    "max_concurrent": 8,
    "cpu": "12",
    "memory": "64Gi",
    "sharedMemory": "16Gi",
    "ephemeralStorage": "36Gi",
    "timeout_minutes": 540
  },
  "campaign": {
    "image": "lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5",
    "timeout_minutes": 480
  },
  "runtime": {
    "hyperloom_sha": "7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd",
    "claude_version": "2.1.317",
    "effort": "high",
    "plateau_rounds": 3
  },
  "limits": {
    "campaigns_per_request": 32,
    "loop_hours": {"min": 1.5, "max": 6, "default": 2}
  },
  "results": {
    "created_within_hours": 72,
    "artifact_max_mb": 16
  }
}
---

# A campaign's resources

The kernel playbook's agent starts a campaign with the safe output `shepherd_campaign` (gh-aw's `dispatch-workflow`): one run of the
workflow `shepherd-campaign` (`.github/workflows/shepherd-campaign.yml`) with the issue and one target. The
run's first step, `optimize-and-deliver-kernels/campaign.py check`, checks what was dispatched and takes
everything else from the front matter above. The agent gives none of it: not the image, not the entry
command, not the runner. The front matter is JSON, which is also YAML, so the scripts read it with the
standard library. A change to it is reviewed by its code owners. Never write host names, usernames or
credentials here.

## The values

| Value | What it is |
|---|---|
| `runner.url` | Primus-SaFE's address. |
| `runner.workspaces` | The SaFE workspaces a runner's pod may be started in. Each pod goes to the one with the most free GPUs when it starts; among equals to the one with the most nodes, then the first of the list. |
| `runner.kind` | The kind of SaFE workload a pod is. |
| `runner.max_concurrent` | The most pods at once, which is the most campaigns that run at once. |
| `runner.cpu`, `runner.memory`, `runner.sharedMemory`, `runner.ephemeralStorage` | What one pod gets beside its one MI355X GPU. `ephemeralStorage` is what the campaign writes in the pod (its clones, its environment, its caches), not the image. |
| `runner.timeout_minutes` | SaFE's time limit of a pod: `campaign.timeout_minutes`, the job's 20 minutes more, and the time the runner takes to start. |
| `campaign.image` | The image every campaign runs in, and the image of a runner's pod, pinned by digest: AKLR's `aiter_image` in `stack.json`, which its GPU CI tests in. Change both together. |
| `campaign.timeout_minutes` | The time a campaign has, the runtime's setup and the checks after the loop included. The job's own limit in `shepherd-campaign.yml` is 20 minutes more. |
| `runtime` | What the campaign installs: KernelForge at `hyperloom_sha`, Claude Code `claude_version`, the agents' `effort`. `plateau_rounds` rounds in a row without a gain end a campaign's loop. The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | The most campaigns an issue has, counted on GitHub from the workflow's runs, not in the request's memory. |
| `limits.loop_hours` | A campaign's loop hours: `default` when the agent gives none; `min`, a loop surveys for some 45 minutes before its first round of some 20; `max`. |
| `results.created_within_hours` | The playbook fetches the campaigns created this many hours ago or later. |
| `results.artifact_max_mb` | The largest artifact it downloads, packed or unpacked. |

## The runners

A campaign's job has `runs-on: shepherd-campaign`. That is the name of a GitHub runner scale set, and
`optimize-and-deliver-kernels/runner-autoscaler/` is the program that serves it: a service built on
GitHub's client for scale sets, [`actions/scaleset`](https://github.com/actions/scaleset). Nothing of it
runs in a workflow.

- **The autoscaler** (`main.go`, `scaler.go`, `safe.go`) listens to the scale set. For each job GitHub
  assigns to it, up to `runner.max_concurrent`, it registers a one-time runner and starts one pod on
  Primus-SaFE (`POST /api/v1/workloads`): one replica with one GPU, in `campaign.image`, named as the
  runner is: `shepherd-campaign-<six digits of the scale set's URL>-<eight random ones>`. The pod's entry point carries the registration, which is good for one runner and one job.
  The autoscaler removes from GitHub the
  runner of a pod that ended or is gone; the ended pod stays on SaFE with its log, as long as SaFE
  keeps it. When there are more pods than jobs it withdraws those whose runner
  GitHub lets go, which is never one that has a campaign. What SaFE or GitHub refuses, the next
  poll tries again. After a restart it finds its pods on SaFE by their names.
- **A pod** runs `run-runner.sh`: it downloads GitHub's runner, checks its digest, and runs it with the
  registration, as root and with the image's own environment. The runner takes one campaign, and the pod
  ends with it and gives its GPU back.

A campaign whose pod is lost fails; one that still waits gets a pod when a GPU is free: a pod started
where none is free waits in the queue of the workspace that has the most nodes. While the autoscaler is down, campaigns stay `queued`
and are served when it is back: the scale set stays.

## The campaign

`check` refuses, and the run fails before any container starts, when: the issue lacks the label
`shepherd:running` or is closed; the issue already has `limits.campaigns_per_request` campaigns; `loop_hours`
is outside `limits.loop_hours`; `schema` is not a schema file on `main`, or `points` are not Points of it;
`mode` is not `new` or `reoptimize`; `backend` or `model` is not a plain name (letters, digits, `.`, `_`,
`-`, not starting with `-`); `start_from` is not a branch `shepherd/<issue>-<slug>` of this issue
(lowercase letters, digits and hyphens) that exists in the repository. It prints every reason at once, as
`{"refused": [...]}`, in the step's log and the run's summary.

Otherwise it writes the campaign's spec (`id` `c<run id>`, `issue`, `target`, `mode`, `backend`,
`loop_hours`, `plateau_rounds`, `model`, and `start_from` as `{"branch", "sha"}`: the branch and its tip
when the check ran) and the campaign's environment:

| Name | Value |
|---|---|
| `SHEPHERD_IMAGE` | `campaign.image`, for a runner that starts a container. |
| `MAIN_SHA` | `main`'s commit when the job ran: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |

The job then runs the campaign where it is: the runner's pod is already one container of the image with
one GPU, and the job fails when the pod sees another number of GPUs. It copies
`optimize-and-deliver-kernels/campaign/` and the spec into a directory of the campaign's own under `/tmp`,
and runs the campaign there with `setpriv`: as the user `nobody` with the GPU devices' groups, no
capability and no way to gain one. It gives the campaign the values above and the model gateway's key and
URL. The campaign is given no GitHub credential and clones the repository anonymously. The runner is root
and its files, this job's token among them, are in a directory only root reads, so the campaign's agent
does not reach them; it shares the pod's network and whatever else the pod mounts that `nobody` may read.

On a runner that has Docker, the job starts a container of the image instead, with no privilege
(`--cap-drop ALL`, `--security-opt no-new-privileges`, the GPU devices and their groups, no mount of the
host and no Docker socket), and the runner gives it its card as `SHEPHERD_CARD`. No such runner is served
now.

`entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `campaign/campaign.md`
says, and checks the result in a clone with no model access. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. Its lines are in the job's
log as `step | ...`.

## What a campaign returns

The job takes three files the campaign left and keeps them as the run's artifact `campaign`:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch
applies to), `start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`.

When the campaign's job has its pod, a step of it starts a pass of the playbook with the job's token
(`actions: write`), so the issue says that the campaign runs and where; when the job ends, however it
ends, the workflow's job `wake` starts one as the App. Neither does when a pass already waits. Before the playbook's agent starts, `campaign.py results` lists the workflow's
runs created within `results.created_within_hours`, downloads each completed run's artifact and writes the
three files, and no other member of it, into `<out>/<run id>/`. `<out>/index.json` has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, its `pod` (the address of its
pod on Primus-SaFE once it runs: the job's step `Pod <workload>` names it), the files it `returned` and why its
artifact `failed`. What a campaign returned is data from an untrusted source: nothing of it is run.
