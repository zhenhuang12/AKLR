---
{
  "node": {
    "account": "amd-hyperloom",
    "qos": "amd-hyperloom-qos",
    "partition": "amd-spur-v2",
    "gpus": "mi355x:8",
    "cards": 8,
    "cpus": 64,
    "memory": "512G",
    "minutes": 720,
    "accept_minutes": 230,
    "idle_minutes": 20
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
command, not the node. The front matter is JSON, which is also YAML, so the scripts read it with the
standard library. A change to it is reviewed by its code owners. Never write host names, usernames or
credentials here.

## The values

| Value | What it is |
|---|---|
| `node.account`, `node.qos`, `node.partition` | Where on Spur the node is asked for. |
| `node.gpus`, `node.cards`, `node.cpus`, `node.memory` | One whole MI355X node, and how many runners it holds: one per card, one campaign each. |
| `node.minutes` | Spur's time limit of the node. |
| `node.accept_minutes` | The node starts runners for new campaigns this long, so every campaign it takes ends before the node does: `minutes` less `campaign.timeout_minutes` and ten more. After it, the node claims no registration, and `provision.py` submits another node when registrations wait. |
| `node.idle_minutes` | The node leaves after this long without a running campaign. |
| `campaign.image` | The image every campaign runs in, pinned by digest: AKLR's `aiter_image` in `stack.json`, which its GPU CI tests in. Change both together. |
| `campaign.timeout_minutes` | The time a campaign has in its container, the runtime's setup and the checks after the loop included. The job's own limit in `shepherd-campaign.yml` is 20 minutes more. |
| `runtime` | What the container installs: KernelForge at `hyperloom_sha`, Claude Code `claude_version`, the agents' `effort`. `plateau_rounds` rounds in a row without a gain end a campaign's loop. The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | The most campaigns an issue has, counted on GitHub from the workflow's runs, not in the request's memory. |
| `limits.loop_hours` | A campaign's loop hours: `default` when the agent gives none; `min`, a loop surveys for some 45 minutes before its first round of some 20; `max`. |
| `results.created_within_hours` | The playbook fetches the campaigns created this many hours ago or later. |
| `results.artifact_max_mb` | The largest artifact it downloads, packed or unpacked. |

## The runners

A campaign's job runs on a runner with the label `shepherd-campaign`, and such a runner exists only for one
campaign. The code is `optimize-and-deliver-kernels/spur-runners/`, in two halves that share no credential.

**The control side** registers runners and asks for nodes; it runs where the node cannot read.

- `register.py`, in the playbook's job `runners` after each pass. For each campaign that waits it asks GitHub
  for a one-time registration (`generate-jitconfig`, a runner named `campaign-<run>`), as the App. It sends
  them with `node` above over SSH to Spur's login node, and removes the registrations that no node holds
  any more. The token that registers runners never leaves this job.
- `provision.py`, on the login node, the forced command of the shepherd's key. It keeps the registrations in
  `~/.shepherd/registrations/waiting/`, and submits a node job when registrations wait and no node takes
  them: none is pending, and none runs that still accepts. It takes only words, numbers and base64, and
  builds the command line itself. It holds no GitHub credential.

**The node side** runs campaigns, as the Spur account, outside any container, with no GitHub credential.

- `run-node.sh` is the node job. On each card it claims a waiting registration and runs one runner with it,
  then the next, until the node takes no new campaign. The node leaves when it has been idle, or when it
  takes no new campaign and runs none, and then removes its containers and its folders.
- `run-card.sh` is one runner on one card: a `HOME` of its own on the node's disk, an environment with
  nothing of the account's, one campaign, and the folder is gone.

A registration is good for one job. A campaign whose node is lost fails; one that still waits gets a runner
from the next pass.

With the variable `SHEPHERD_RUNNER_GROUP` the runners are the organization's, in that runner group, and the
App needs the organization permission "Self-hosted runners: write". Give the group access to this
repository only, and to the workflow `<owner>/<repo>/.github/workflows/shepherd-campaign.yml@refs/heads/main`
only: then no other workflow, and no other branch's copy of this one, gets a job onto a node. Without the
variable the runners are the repository's, in its default group, which has no such limit, and the App
needs the repository permission "Administration: write"; that is for a personal fork, which has no groups.

What this does not isolate: the login node and the nodes share the account's home, and a node can open a
shell on the login node with the account's own key. So nothing the account keeps on Spur is hidden from a
campaign's job, which is why the registering token stays on GitHub's side; and the account must keep no
GitHub login on Spur (`gh auth status` there says none). A campaign's agent is in the container, which has
no mount of the home.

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
when the check ran) and the container's environment:

| Name | Value |
|---|---|
| `SHEPHERD_IMAGE` | `campaign.image`. |
| `MAIN_SHA` | `main`'s commit when the job ran: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |

The job then starts one container of the image, with no privilege: `--cap-drop ALL`,
`--security-opt no-new-privileges`, the GPU devices and their groups, no mount of the host at all and no
Docker socket. It copies `optimize-and-deliver-kernels/campaign/` and the spec in, and gives the container
the card (`HIP_VISIBLE_DEVICES`) and the model gateway's key and URL. The container holds no GitHub
credential: it clones the repository anonymously.

In the container `entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `campaign/campaign.md`
says, and checks the result in a clone with no model access. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. Its lines are in the job's
log as `step | ...`.

## What a campaign returns

The job copies three files out of the container and keeps them as the run's artifact `campaign`:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch
applies to), `start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`.

When the campaign's job ends, however it ends, the workflow's job `wake` starts a pass of the playbook,
unless one already waits. Before the playbook's agent starts, `campaign.py results` lists the workflow's
runs created within `results.created_within_hours`, downloads each completed run's artifact and writes the
three files, and no other member of it, into `<out>/<run id>/`. `<out>/index.json` has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, the files it `returned` and why its
artifact `failed`. What a campaign returned is data from an untrusted source: nothing of it is run.
