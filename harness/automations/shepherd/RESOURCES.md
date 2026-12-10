---
{
  "node": {
    "account": "amd-hyperloom",
    "qos": "amd-hyperloom-qos",
    "partition": "amd-spur-v2",
    "count": 1,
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
| `node.account`, `node.qos`, `node.partition` | Where on Spur a node is asked for. |
| `node.count` | The most nodes that take campaigns at once. |
| `node.gpus`, `node.cards`, `node.cpus`, `node.memory` | One whole MI355X node, and how many runners it holds: one per card, one campaign each. |
| `node.minutes` | Spur's time limit of a node. |
| `node.accept_minutes` | A node starts runners for new campaigns this long, so every campaign it takes ends before the node does: `minutes` less `campaign.timeout_minutes` and ten more. After it, the autoscaler removes the node's runners that run no campaign, and asks for another node when campaigns wait: the campaigns still running on this one do not count against `node.count`. |
| `node.idle_minutes` | A node leaves after this long without a running campaign. |
| `campaign.image` | The image every campaign runs in, pinned by digest: AKLR's `aiter_image` in `stack.json`, which its GPU CI tests in. Change both together. |
| `campaign.timeout_minutes` | The time a campaign has in its container, the runtime's setup and the checks after the loop included. The job's own limit in `shepherd-campaign.yml` is 20 minutes more. |
| `runtime` | What the container installs: KernelForge at `hyperloom_sha`, Claude Code `claude_version`, the agents' `effort`. `plateau_rounds` rounds in a row without a gain end a campaign's loop. The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | The most campaigns an issue has, counted on GitHub from the workflow's runs, not in the request's memory. |
| `limits.loop_hours` | A campaign's loop hours: `default` when the agent gives none; `min`, a loop surveys for some 45 minutes before its first round of some 20; `max`. |
| `results.created_within_hours` | The playbook fetches the campaigns created this many hours ago or later. |
| `results.artifact_max_mb` | The largest artifact it downloads, packed or unpacked. |

## The runners

A campaign's job has `runs-on: shepherd-campaign`. That is the name of a GitHub runner scale set, and
`optimize-and-deliver-kernels/runner-autoscaler/` is the program that serves it: a service on Spur's login
node, built on GitHub's client for scale sets, [`actions/scaleset`](https://github.com/actions/scaleset).
Nothing of it runs in a workflow.

- **The autoscaler** (`main.go`, `scaler.go`, `spur.go`) listens to the scale set. For each job GitHub
  assigns to it, up to `node.cards` times `node.count`, it registers a one-time runner and keeps the
  registration as a file in `~/.shepherd/registrations/waiting/`. When more registrations wait than the
  nodes have free cards, and no node is pending, it submits a node job to Spur (`spur submit`, named
  `shepherd-runners`) with the values of `node` above. It withdraws a registration no job waits for, and
  removes from GitHub the runners that ended and those of a node that is gone; a runner GitHub does not
  remove keeps its file, and the next poll tries again.
- **A node** runs `run-node.sh` as the Spur account, outside any container. Each card claims a waiting
  registration by renaming it into `registrations/claimed/<node job>/`, and `run-card.sh` runs one runner
  with it: in a home of its own under the node's `/tmp`, with an environment that holds nothing of the
  account's. The runner takes one campaign and is gone; the card marks its registration as ended (a dot before the
  name) and claims the next. The node leaves when it
  has been idle, or when it takes no new campaign and runs none, and removes its containers.

A campaign whose node is lost fails; one that still waits gets a runner on the next node. While the
autoscaler is down, campaigns stay `queued` and are served when it is back: the scale set stays.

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
