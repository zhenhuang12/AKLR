# optimize-and-deliver-kernels

The kernel playbook's own code, and how a campaign runs: `campaign.py` checks what a run was dispatched
with and fetches what campaigns returned, and `campaign/` is what a campaign runs. Of the values named here,
`runner` is the json block of the section "Resource configuration" of
[`.github/workflows/shared/safe-mcp.md`](../../../../.github/workflows/shared/safe-mcp.md), which the launcher reads and
`campaign.py` does not; the image is `stack.json`'s
`aiter_image`, and `limits`, `campaign`, `runtime` and `results` are the playbook's own, the `json` block of
the section "Task configuration" in
[`playbooks/optimize-and-deliver-kernels.md`](../playbooks/optimize-and-deliver-kernels.md).

The shepherd's agent, following the playbook, starts a run of the workflow `run-on-safe`
(`.github/workflows/run-on-safe.yml`) with gh-aw's `dispatch-workflow` tool `run_on_safe`, on `main`, at most 32 a pass:
`task` `optimize-and-deliver-kernels`, `issue`, `workspace`, optional pod sizes as strings of whole numbers,
and `payload`, a JSON string `{"slug", "model", "targets"}` with 1 to `limits.campaigns_per_gpu.max`
targets. The agent chooses the workspace and sizes within `runner`; the image, entry command and runner
are not its to give.

| Value | More about it |
|---|---|
| `runner.allowed_workspaces` | The agent picks one per run from what Primus-SaFE's MCP tools show free; `provision` refuses any other. |
| `runner.defaults`, `runner.limits` | The pod's sizes when the call gives none, and the ranges a call's sizes stay within. Every pod has one GPU, which is not a setting. |
| `runner.defaults.ephemeral_storage_gi` | What the campaign writes in the pod (its clones, its environment, its caches), not the image. |
| `runner.defaults.timeout_minutes` | SaFE's time limit of a pod: at least `campaign.timeout_minutes`, the job's 20 minutes more and the time the runner takes to start, and at least `limits.loop_hours.max` and 90 minutes more. It and `runner.limits.timeout_minutes.max` are 360: SaFE refuses a longer timeout in the allowed workspaces without the long-runtime grant. A test holds all three. |
| `runner.max_concurrent` | The most shepherd pods not yet ended, over every allowed workspace; `provision` refuses a run past it. |
| `campaign.timeout_minutes` | The job `execute`'s own limit in `run-on-safe.yml` is 20 minutes more. |
| `runtime` | The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | A run's title says how many campaigns it has; nothing is counted from the request's memory. |
| `limits.loop_hours.min` | A loop surveys for some 45 minutes before its first round of some 20. |
| `results.artifact_max_mb` | Packed or unpacked. A run's artifact may be `limits.campaigns_per_gpu.max` times that. |

## The runners

A run has four kinds of job. `provision` runs on `aklr-shepherd`, one at a time and only on `main`: it
runs `campaign.py check` with `SHEPHERD_INPUTS_JSON` before spending anything, then
[`scripts/safe_launcher.py`](../scripts/safe_launcher.py) `provision`, which registers a one-time runner
with a random label `shepherd-jit-<12 hex>` alone, stores the registration, good for one runner and one
job, as `jitconfig` in a general secret only the SaFE account owns, and starts one pod on Primus-SaFE
named `shepherd-<run id>-<run attempt>`: one replica with one GPU, in the image, that mounts the secret.
No credential is in the pod's `entryPoints`. When the secret cannot be created, no pod starts; when the
pod cannot mount or read it, the pod may already exist but its runner does not start.
A step that fails removes what the steps before it made. It writes `runner_label`, `workload_id` and
`secret_id` as outputs, then adds the pod's SaFE link to the step summary; a summary write failure is
only a warning. `execute` runs on that label, checks the inputs again and runs the campaigns.
`cleanup`, on `aklr-shepherd`, deletes the secret once `execute` has ended, however it ended.
`publish-track` puts the run's and the pod's links in its targets' `planned` rows of the request's comment
after `provision`, and marks those rows `queued`. Once SaFE has
taken the pod, `provision` also dispatches `shepherd-wake` with the run's id and attempt, its queue deadline,
which waits 6 hours on the environment `shepherd-queue-timeout`. A completed run on `main`, whatever its
conclusion, starts a wake at once through `shepherd-wake`'s `workflow_run`.

A pod runs [`start_jit_runner.sh`](../scripts/start_jit_runner.sh) as root: it reads the registration from
`/etc/secrets/<secret id>/jitconfig`, makes `/etc/secrets` root's alone, downloads GitHub's runner,
checks its digest, and runs it with the registration and the image's own environment. The runner takes
one job, and the pod ends with it and gives its GPU back.

A campaign whose pod is lost fails. One whose pod waits in its workspace's queue stays `queued`; the
shepherd's pass finds the pod by its exact `displayName` in `workload_list` (its agent has no
`workload_get`). Past 6 hours `Pending` (GPUs may be scarce for hours), or once the pod `Failed` or was
`Evicted`, before its campaign started, the pass calls `cancel_safe_workload` (workload id, run id and
attempt; at most 32 a pass) and dispatches nothing for those targets. The cancel acts after the agent: it checks the pod's
name and workspace, and that the attempt is the run's latest and no runner took `execute`; it cancels
the GitHub run first, then deletes the pod only when that attempt ended `cancelled`, `execute` is still
untaken, and SaFE still shows the same pod. A later pass runs the targets again in another workspace only when
its index is complete, has the run `completed`, and the pod is gone or its workload phase is
`Succeeded`, `Failed`, `Stopped` or `Evicted`; an eviction in the pod's history while the workload is
`Running` never counts. A refused or failed cancel, an attempt not yet terminal, a pod not ended, an
ambiguous match or an index with
`complete: false` dispatches nothing.

A pass's call is a request, not yet an action: the safe outputs act after its agent ends, `provision`
after that, and `execute` only when the pod's runner takes it. Each pass reads what happened.

## The campaign

A run's campaigns are `payload.targets`: a JSON list of 1 to `limits.campaigns_per_gpu.max` objects with
`schema`, `points`, `mode`, `backend`, `loop_hours` and `start_from`, `points` a list or null,
`loop_hours` a number or null, `start_from` a branch or null. `payload.slug` is the first target's slug and
`payload.model` the campaigns' model. The run is titled `campaign #<issue> <slug> x<count>`, `x1` for one.

`check` refuses, and the run fails before any pod starts, when: `task` is not
`optimize-and-deliver-kernels`; `payload` is not such an object, or `slug` is not lowercase letters, digits
and hyphens; the issue lacks the label
`shepherd:running` or is closed; the issue would have more than `limits.campaigns_per_request` campaigns
with this run's, counted over every page of the workflow's runs (a listing it cannot read whole refuses);
`targets` is not such a list or names a target twice; `timeout_minutes` is given and is not a number, or
is under the longest `loop_hours` of the run (`limits.loop_hours.default` for one left out) in minutes
plus 90;
for any campaign of the run: `loop_hours`
is outside `limits.loop_hours`; `schema` is not a schema file on `main`, or with `start_from` at that branch's tip, where an earlier
round may have replaced the target's schema; `points` are not Points of it;
`mode` is not `new` or `reoptimize`; `backend` or `model` is not a plain name (letters, digits, `.`, `_`,
`-`, not starting with `-`); `start_from` is not a branch `shepherd/<issue>-<slug>` of this issue
(lowercase letters, digits and hyphens) that exists in the repository. It prints every reason at once, as
`{"refused": [...]}`, in the step's log and the run's summary.

Otherwise it writes each campaign's spec (`id` `c<run id>`, or `c<run id>-<n>` for the nth of `targets`,
from 0; `issue`, `target`, `mode`, `backend`,
`loop_hours`, `plateau_rounds`, `model`, and `start_from` as `{"branch", "sha"}`: the branch and its tip
when the check ran) and the campaigns' environment:

| Name | Value |
|---|---|
| `MAIN_SHA` | `main`'s commit when the job ran: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |
| `MAX_JOBS` | For several campaigns only: the CPUs the check may use in the pod (its CPU affinity, capped by its cgroups' CPU quota) divided by their number, at least 1: the compile jobs each may run. |

The job then runs the campaign where it is: the runner's pod is already one container of the image with
one GPU, and the job fails when the pod sees another number of GPUs. It copies
`optimize-and-deliver-kernels/campaign/` and the spec into a directory of the campaign's own under `/tmp`,
and runs the campaign there with `setpriv`: as the user `nobody` with the GPU devices' groups, no
capability and no way to gain one. It gives the campaign the values above and the model gateway's key and
URL. The campaign is given no GitHub credential and clones the repository anonymously. The runner is root
and its files, this job's token among them, are in a directory only root reads, and `/etc/secrets` is
root's alone, so the campaign's agent reaches neither; it shares the pod's network and whatever else the
pod mounts that `nobody` may read.

**Several campaigns in one pod** run side by side, each as its own `setpriv` process with its own
directory, home, clone and caches. Two things are shared. The runtime: the first campaign to come installs
it once (`bootstrap.sh`, into `RUNTIME_DIR`), makes it read-only, and the others clone from it
(`git clone --shared`). And the GPU: `SHEPHERD_GPU_LOCK_FILE` names a lock file, and what measures on the GPU
holds it (`flock`), one campaign at a time: `forge_task prepare`, `aklr validate` and the stress check in
`run_campaign.sh`, and every measuring call of the task's driver, which is how KernelForge's loop takes its
turn. The campaigns are of one issue and run as the same user: they are not isolated from each other. A
measurement waits for its turn inside whatever time limit it has, so campaigns that share a pod are slower,
each of them, than alone. A line of the job's log starts with its campaign's place, `<n> | `.

`entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `campaign/campaign.md`
says, and checks the result in a clone with no model access. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. Its lines are in the job's
log as `step | ...`.

## What a campaign returns

The job takes three files the campaign left and keeps them as the artifact `campaign-<run attempt>`, named anew on every attempt:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them. Of several campaigns, the nth one's files are in the artifact's folder
`<n>/`, from 0, in the order of `targets`.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch
applies to), `start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`.

When a run on `main` completes, however it ends, `shepherd-wake` starts a pass over its request. Before the
agent of such a pass starts, `campaign.py collect-results` uses the REST API to list the workflow's
runs created within `results.created_within_hours`, which may include many older runs. It downloads each completed run's artifact of its current attempt
with `timeout --kill-after=10 600 gh api` (`campaign-<attempt>`; an earlier
attempt's is never read, so a re-run that returned nothing has `failed`) and writes the
three files, and no other member of it, into `<out>/<run id>/`, or `<out>/<run id>/<n>/` for the nth of
several. `<out>/index.json` has `complete` and `campaigns`, which has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, `attempt` (a whole number),
`workload_name` (`shepherd-<run id>-<attempt>`), the files it `returned` and why its artifact `failed`.
`complete` is `false`, with an `incomplete` reason, when GitHub listed fewer runs than were created
in that window; a run missing from such an index is unknown, not ended.
The agent finds the pod's workload id by that exact name and links
`https://global.primus-safe.amd.com/training/detail?id=<workload id>`. What a campaign returned is data from an untrusted source: nothing of it is run.
