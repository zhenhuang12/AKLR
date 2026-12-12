# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, campaigns on MI355X GPUs run the optimization, and
what passes comes back as draft pull requests. A person reviews and merges them. It also upgrades AKLR's
stack and releases AKLR every two weeks. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw), and uses gh-aw's own features wherever one
exists.

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue
`shepherd`, or start the shepherd by hand with the issue's number
(`gh workflow run shepherd.lock.yml -f item_number=<n>`).
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), how far (a speedup; the default is AKLR's entry bar) and
limits (loop hours, number of campaigns, a deadline) within the ranges the kernel playbook's `## Task configuration` gives. A
request no playbook does (a question, a review, a change to code or documents) is an ordinary task, which the
same agent does itself.

The agent keeps one comment on the issue, which it rewrites as the request moves. The request's status is a label: `shepherd:running` (a playbook's
work goes on), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-diagnose` (it could not go on, and
the doctor is looking), `shepherd:needs-owner` (the doctor's question for you) or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- While the label `shepherd` is on the issue, the shepherd has not answered yet, or its run failed.
- Closing the issue stops the request: the next pass marks it `done` and starts nothing more; a campaign
  that runs ends by itself. Open pull requests stay. Merging is always a person's.

## How a request runs

1. **Entry.** One workflow, the **shepherd** (`workflows/shepherd.md`), has the one agent that works on
   requests. The label starts it (`label_command`, for members only: `roles`); so does a campaign that
   ends (`workflow_dispatch`, as the App) and every hour (`schedule`), and those two make a pass over every
   request labeled `shepherd:running`. A step of its `pre_activation` job looks for such an issue first,
   without an agent: with none, a timed or woken run ends there. Runs queue behind one another
   (`concurrency` with `queue: max`), so one run at a time writes the requests' files.
2. **Route.** The agent routes a new request by the table in its prompt: to a **playbook**, a page under
   `playbooks/` that says how one kind of work is done (`optimize-and-deliver-kernels`); to the doctor,
   when the request asks why the shepherd stopped (the label `shepherd:needs-diagnose` starts it); or to
   an ordinary task, which it does itself and answers with a draft pull request. It writes
   `Playbook: <name>` into the request's file and, in the same run, reads that playbook's page and follows
   it: no second workflow starts. A later pass reads the line and classifies nothing. It replaces the label
   `shepherd` by the request's status (`replace-label`), so the issue is never without one. Each request
   has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared with the doctor): the
   text as labeled, its playbook, the gate, the plan, the campaigns, the pull requests and a log. Agents
   read and write it; nothing is counted from it.
3. **Gate.** Following the kernel playbook, the agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It derives each campaign's configuration (its loop hours, how many share a GPU) from what the
   request asks and how hard the target is, comments the gate and starts the campaigns at once.
4. **Campaign.** The agent starts campaigns with gh-aw's `dispatch-workflow` (`run_on_safe`, at most 32
   per pass): each call is a run of the hand-written workflow `run-on-safe` on `main`, with `task`,
   `issue`, a Primus-SaFE `workspace`, optional pod sizes (strings of whole numbers) and `payload`, a JSON string with the first
   target's `slug`, `model` and 1 to 4 `targets`. The run is titled `campaign #<issue> <slug> x<count>`.
   Its campaigns share the run's pod and take turns on its GPU. In the pod, as a user without privileges,
   each campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked
   by a script in a clone with no model access. A `timeout_minutes` the call gives must cover its longest
   `loop_hours` and 90 minutes more; the default does for any `loop_hours` the playbook allows. The run keeps `result.json`, the log tail and the patch of
   each campaign's commits as its artifact `campaign-<run attempt>`. A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: it starts from that branch's tip and returns only what it adds.
5. **Pods.** Nothing holds a GPU while no campaign needs one. The agent reads Primus-SaFE through a
   read-only MCP server (`workflows/shared/safe-mcp.md`) and picks each run's workspace and pod sizes.
   The run's job `provision`, on `aklr-shepherd`, runs `campaign.py check` and then
   `scripts/safe_launcher.py provision`: it checks the workspace and sizes, registers a one-time runner
   with a random label `shepherd-jit-<12 hex>`, stores its registration in a SaFE secret of its own, and
   starts the one-GPU pod `shepherd-<run id>-<attempt>`, which mounts that secret.
   Its job `execute` runs on that label alone, and its job `cleanup` deletes the secret however the run
   ends. The next pass matches the run and its pod exactly and puts both links into the request's comment.
   A pod `Pending` for more than 6 hours, or `Failed` or `Evicted` before its campaign started, is
   cancelled by one pass and its targets run again only on a later pass that sees the run cancelled before its campaign began and the pod gone or ended.
   [`optimize-and-deliver-kernels/README.md`](optimize-and-deliver-kernels/README.md) says how.
6. **Judge.** A run's job `wake-provisioned` starts a pass of the shepherd after `provision`, for the
   links, and its job `wake` when the run ends, and one also runs every hour while an
   issue is labeled `shepherd:running`. Before the agent of such a pass starts (not of one a label
   started, which has nothing to harvest), a step runs `campaign.py results`, which downloads the artifacts of the campaigns of the last days to
   `/tmp/gh-aw/agent/shepherd-campaigns/` with an `index.json`. The agent reads that as data, judges each
   campaign against the gate and keeps **one branch and one draft pull request per target**,
   `shepherd/<issue>-<slug>`: the first round with a verified gain applies its patch and opens the pull
   request (`create-pull-request`, the branch keeps its name); each later round with a gain adds its patch to
   the same pull request (`push-to-pull-request-branch`). A pull request below the gate stays a draft and says
   how far it is. What the rounds learned goes into the target's pull request, or into a pull request of its
   own that changes only the kernel optimization book. A pull request that changes a kernel gets the label
   `ci:gpu`, its GPU CI being the independent check; one of knowledge alone does not.
7. **Finish.** When nothing is left, the agent comments the outcome and sets `shepherd:done`, or `idle` when
   more could still pay.

The agents hold no key and write only through gh-aw safe outputs. The SaFE key, the secret
`SHEPHERD_SAFE_API_KEY`, is read by the MCP gateway (the agent's container is started without it, and its tools there only read), by
`run-on-safe`'s jobs `provision`, which also holds the App's token that registers runners, and `cleanup`,
and by the safe-output job `cancel-safe-workload`. The agents of the shepherd and the doctor do not have
`workload_get`, since a workload's whole spec is not theirs to read, and their firewall blocks
`global.primus-safe.amd.com`: only the gateway reaches it. No pod sees either key. A pod gets one
registration, good for one runner and one job, as the file `/etc/secrets/<secret id>/jitconfig` of a
general secret only the SaFE account owns, never in its `entryPoints`. In the pod the runner is root: it
reads the file and makes `/etc/secrets` root's alone before it takes the job. The campaign runs as
`nobody` without capabilities, in a directory of its own: it is given the model gateway's key and nothing
of GitHub, and the registration, the runner's files and the job's token are out of its reach.

## When it stops

The shepherd never asks you: a request it cannot go on with (a target they cannot resolve,
a limit it does not fit, a failure that repeats) gets the label `shepherd:needs-diagnose`, with what stopped it
in the request's file. The **doctor** (`workflows/diagnose-stops.md`) is started by that label, at once, and
every 15 minutes. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A timed pass first looks, in its `pre_activation` job and without an agent, for
runs that failed or timed out since the pass before it: of every compiled workflow (`*.lock.yml`) but its own, the two fortnightly ones included, and of `run-on-safe.yml`, where a campaign counts once
it has failed a second time. With none, the pass ends there and the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool, the request's campaigns with its GitHub tools, and their pods' phases,
events and logs with the same read-only `primus-safe` tools as the shepherd. A cause in the shepherd's
own files (`harness/automations/shepherd/`, `harness/tests/shepherd/`) gets one draft pull request; a cause
elsewhere gets a comment, or an issue titled `[shepherd-doctor]` when no request is involved. Of a
request's status it changes only that: to go on after `shepherd:needs-owner`, fix the cause or edit the issue,
then label it again. A run of the shepherd that failed left
the label `shepherd` on the issue: take it off first, since only putting it on starts the shepherd.

## Fortnightly stack upgrade and release

`fortnightly-stack-upgrade` has a timer every Monday and `fortnightly-release` every Thursday. A timer does
nothing when a version was released in the seven days before it, so with a release approved on Friday each
acts every second week; a week that releases nothing is tried again the next week. Release versions are
`v<yy>.<m>.<n>`: year, month, and zero-based count of releases that month (for example, `v26.12.0`).

| When (Beijing time) | Who | What |
|---|---|---|
| Monday 09:00, every second week | `fortnightly-stack-upgrade` | If a newer SGLang, vLLM, or aiter exists, adapts AKLR and opens a draft PR (`upgrade-stack`, `ci:gpu`). |
| Each `AKLR-CI` run on the upgrade PR | `fortnightly-stack-upgrade` | Fixes failures or demotes kernels that no longer qualify. Once green, adds CI evidence, marks the PR ready, and pings reviewers. |
| Thursday 10:00 of the same week | `fortnightly-release` | Starts a full `AKLR-CI` run on `main`, or drafts immediately if one is already green on `main`'s head. |
| When that `AKLR-CI` run finishes | `fortnightly-release` | If green, builds and checks the wheel, drafts GitHub Release `v<yy>.<m>.<n>` with the wheel, the source distribution and `SHA256SUMS`, and writes notes with the model and kernel performance CI measured for that commit. If red, opens an issue labeled `release`. |
| When a reviewer approves | Reviewer (`approve` job), then `publish` | Reads the draft on the Releases page and may edit its notes (not its title, tag or target), then approves `approve` in `release-approval`; `publish` then publishes and tags. |

Releases commit nothing to the repository and do not publish to PyPI yet. Rejecting the approval publishes nothing
and starts no doctor (delete the draft, or let the next release replace it); retry a failed `publish` with
"Re-run failed jobs". While a release waits for approval, later runs of `fortnightly-release` wait behind it:
approve or reject it to let them run.
The wheel and the source distribution are signed with where they were built: check a downloaded file with
`gh attestation verify <file> --repo <owner>/<repo>`.
Stack upgrade PRs never block a release; code owners merge them when green. If upstream publishes again before
one is merged, it is closed and a new one is opened from `main`. The upgrade's agent cannot change anything
under `.github/`: a pull request or a push that does is refused, and what a new stack needs there (a check or
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that failed is found by the doctor's
next timed pass.

- **Patch release / retry after fixing `main`**: `gh workflow run fortnightly-release.lock.yml -f now=true`
  (to patch from the latest tag instead of `main`, see `harness/skills/release/SKILL.md`).
- **Trial release**: `gh workflow run fortnightly-release.lock.yml -f now=true -f trial=true` (starts no CI
  run and asks for no approval, so nothing is published; drafts release and notes when `main` has a green
  full `AKLR-CI` run, started with `gh workflow run ci.yaml --ref main -f gpu_priority=high` — delete the
  draft afterwards).
- **Manual stack upgrade**: `gh workflow run fortnightly-stack-upgrade.lock.yml` (close a trial PR before CI
  turns green, since green CI marks it ready and notifies reviewers).
- **Stop**: disable `fortnightly-release` or `fortnightly-stack-upgrade` on GitHub.
- **Labels**: `release` and `upgrade-stack`.
- **GitHub App**: the stack upgrade needs workflows write as well, because a merge of `main` into its pull
  request's branch can carry CI's files.
- **Environment**: before the first release, a repository admin creates the environment `release-approval`
  under Settings → Environments with Required reviewers; publishing is refused while it has none.
- **Model**: both pin theirs in their sources and read no `SHEPHERD_LLM_MODEL`.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The workflows, compiled to `.github/workflows/`: `shepherd.md`, the agent that works on requests, `diagnose-stops.md`, the doctor, and `fortnightly-stack-upgrade.md` and `fortnightly-release.md`, which run on timers and on no request. `shared/` has what agents share: `agent-base.md`, front matter alone (the engine, the App, the empty workspace, the network, threat detection), `output-style.md`, how a comment reads, and `safe-mcp.md`, Primus-SaFE's MCP server with only its reading tools, for the shepherd and the doctor. A workflow declares its own tools, the requests' memory included; the shepherd's prompt says what a request is, its status labels and its file. |
| [`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md) | Primus-SaFE's read-only MCP server, how agents read it and choose a workspace, and its `## Resource configuration`: `allowed_workspaces`, `defaults` and `limits` for `cpu`, `memory_gi`, `shared_memory_gi`, `ephemeral_storage_gi` and `timeout_minutes`, and `max_concurrent`. Every pod is a `PyTorchJob` with one MI355X GPU, fixed in code; its image is `stack.json`'s `aiter_image`, and the launcher's API origin comes from the MCP URL. The shepherd and the doctor have it in their prompts; `safe_config.py` reads its resources for `safe_launcher.py`. |
| [`scripts/safe_config.py`](scripts/safe_config.py), [`scripts/safe_launcher.py`](scripts/safe_launcher.py), [`scripts/run-runner.sh`](scripts/run-runner.sh) | `safe_config.py` names the pod sizes (`SIZES`) and reads the resource configuration; only its `safe_origin` parses the frontmatter, with PyYAML imported there, so `campaign.py` and the pods need no PyYAML. `run-on-safe`'s job `provision` runs the launcher to check the call, register a one-time runner, store its secret and start its pod, undoing each step when a later one fails; its job `cleanup` runs it to delete the secret; the safe-output job `cancel-safe-workload` runs it to delete the exact pod of a run attempt; `run-runner.sh` is what the pod runs. |
| [`playbooks/`](playbooks) | One page per kind of work, read by the shepherd's agent when a request is routed to it, and not compiled. A playbook's own limits are the `json` block of its `## Task configuration`. [`example.md`](playbooks/example.md) is what every playbook has: copy it to start one. |
| [`optimize-and-deliver-kernels/`](optimize-and-deliver-kernels) | The kernel playbook's own code, and its `README.md` on how a campaign runs and what it returns: `campaign.py` (checks a campaign, fetches what campaigns returned) and `campaign/` (what a campaign runs, with its agent's prompt `campaign.md`). |
| `.github/workflows/run-on-safe.yml` | The campaign's workflow, written by hand: it has no agent of gh-aw's. `provision` checks the call and starts the pod, `execute` runs the campaigns on its one-time runner, `cleanup` deletes the runner's secret, `wake-provisioned` and `wake` start a pass of the shepherd after `provision` and when the run ends, unless one already waits. |
| [`scripts/release.py`](scripts/release.py) | What the two fortnightly workflows run without a model: which phase a run is in, the build, the draft, the report, the publishing. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the workflows. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it) and `ci:gpu`, and a GitHub App installed on it with issues, pull requests, contents,
actions and administration write. Safe outputs act as the App, and both workflows let its bot `aklr-shepherd[bot]` start them
(`on.bots`). The repository must be readable without credentials: a campaign clones it anonymously over https.
Then:

- **The environment `shepherd`** (Settings → Environments) holds the shepherd's secrets and variables, as
  `bot`, `agentx-bot` and `e2e-perf-bot` hold those of the other workflows: every job that reads one names
  it (`environment: {name: shepherd, deployment: false}`, so a run leaves no deployment record). Limit its
  deployment branches to `main`. Give it no required reviewers and no wait timer: one run has several jobs
  in the environment, and each would wait.
  - Secrets: `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
    the campaigns), `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SAFE_API_KEY` (a Primus-SaFE API key of an
    account that may read, start and delete workloads in `allowed_workspaces`, and create and delete its own
    general secrets; the pods and secrets are that account's).
  - Variables: `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL` (the model gateway's
    URL for a campaign). `SHEPHERD_SAFE_CA`, optional: the PEM chain of the CA that signs SaFE's certificate,
    when the system's trust lacks it. The MCP gateway trusts SaFE with it (`ca-cert-file` in
    `shared/safe-mcp.md`, whose step writes it, or the system's bundle without it); `safe_launcher.py`, in
    `provision`, `cleanup` and `cancel-safe-workload`, adds it to the system's trust for SaFE's calls alone,
    never GitHub's.
- **The App's tokens.** `run-on-safe`'s `provision` job mints a token with only repository
  `Administration` write, to register runners. The safe-output job `cancel-safe-workload` and the
  `wake` jobs mint separate tokens with `Actions` write. Install both permissions on the App. See
  [The GPU pods](#the-gpu-pods).
- **Primus-SaFE.** A pod must reach GitHub and the model gateway, and mount the account's general secret
  at `/etc/secrets/<secret id>/jitconfig`. If the secret cannot be created, `provision` starts no pod.
  If the pod cannot mount or read it, the pod may already exist but its runner does not start; nothing
  falls back to the entry point, and the run's cleanup and the shepherd's later passes handle the pod.
- **The image** (`stack.json`'s `aiter_image`) has `git`, `curl`, `tar`, `sha256sum`, `setpriv`, `flock`, `python3` and the libraries
  GitHub's runner needs. It runs no Docker; a campaign gets no `SHEPHERD_IMAGE` or `SHEPHERD_CARD`.
- **Nothing running.** Merge a change to the shepherd when no campaign is `queued` or `in_progress` and no
  request is `shepherd:running`: a campaign started under the old design returns its results in a form the
  new one does not read.

The model gateway's URL is not a variable: `workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

### Check a deployment

Before the first real dispatch, and after a change to the SaFE account, the image or the runners:

1. On each `aklr-shepherd` runner, `python3 -I -c 'import yaml'` succeeds.
2. As the SaFE account, create a general secret with a dummy `jitconfig` (no registration), and a
   one-GPU pod in an allowed workspace, image `aiter_image`, that mounts it and only lists
   `/etc/secrets`. Check that the file is at `/etc/secrets/<secret id>/jitconfig`, that the pod's spec
   and `entryPoints` carry no secret, and that after `run-runner.sh`'s restriction `nobody` cannot read
   it. Delete the pod and the secret, and check both are gone.
3. In a shepherd run, the agent's network log shows `global.primus-safe.amd.com` blocked, and its
   `primus-safe` tools list no `workload_get`.

Print and keep no secret value, real or dummy, while checking.

Also compare a new pod's `creationTime` with the time it was created: when SaFE gives it without a zone,
it must be UTC, as the 6-hour `Pending` rule assumes.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners. It must reach GitHub and the model gateway. A campaign's job runs elsewhere: on the
one-time runner registered for it, in a pod of its own on Primus-SaFE.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox and MCP gateway with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3`, PyYAML for that `python3` (found under
`python3 -I`, so not in a user site or `PYTHONPATH`) and `iptables` added, and an entrypoint that starts
the inner Docker, registers the runner once and runs it. A job installs nothing, so a new dependency goes into
the image before the workflow that needs it merges. Only these control runners need PyYAML; a pod does
not.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker aklr-shepherd-runner
```

Run two of them, so the doctor does not wait for a pass of the shepherd. The entrypoint gives a runner
its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`, its own volume
`aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`. Stop a container
with `docker stop`, not `docker rm -f`, or GitHub holds the runner's session for a while.

## The GPU pods

No service runs beside the workflows. The shepherd's agent reads Primus-SaFE through its MCP server
(`https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp`), with only the reading tools
`shared/safe-mcp.md` lists, and writes nothing there.

- **`run_on_safe`** is gh-aw's `dispatch-workflow` to `run-on-safe` on `main`. When a pass labels a
  request `shepherd:running`, the dispatches depend on that `replace_label`. The run's `provision` job
  (one at a time, `main` only) runs `campaign.py check` with `SHEPHERD_INPUTS` before spending anything,
  then `safe_launcher.py provision`: a workspace of `allowed_workspaces`, every size within `limits`,
  fewer than `max_concurrent` pods; a one-time runner `shepherd-jit-<12 hex>` in the default runner group;
  a general secret of the SaFE account with the registration as `jitconfig`; the pod
  `shepherd-<run id>-<attempt>` (`stack.json`'s `aiter_image` on `main`, entry point
  `scripts/run-runner.sh`, the secret mounted). A step that fails removes what the steps before it made.
  Its outputs `runner_label`, `workload_id` and `secret_id` go to `execute` and `cleanup`; `cleanup`
  deletes the secret after `execute`, however it ended.
- **`cancel_safe_workload`** takes `workload_id`, `run_id`, `attempt` and `reason`. It acts only when the
  pod's `displayName` is exactly `shepherd-<run_id>-<attempt>` in an allowed workspace and that attempt
  is the run's latest and has not started its campaign. It cancels the GitHub run first, and only once
  GitHub shows that attempt `completed` reads the pod from SaFE again and deletes it if it still matches.
  An attempt not yet terminal leaves the pod for a later pass.

The agent matches a dispatched run by issue, first slug and count to the one run not yet in the request's
file, then its pod by exact `displayName` and workspace, and records run id, attempt, workload id and
workspace in the request's file; an ambiguous match is left for a later pass. GPUs may be scarce for hours,
so a pod may stay `Pending` for up to 6 hours, counted from SaFE's `creationTime`; a `creationTime`
without a zone is taken as UTC. A pass cancels only a pod `Pending` for more than that,
or `Failed` or `Evicted`, before its campaign started; it dispatches nothing for those targets. A later
pass runs them again only when its index is complete; the cancelled attempt is still the run's latest,
`completed` with conclusion `cancelled`; its `execute` never started; and the pod is gone or has ended
(its workload phase `Succeeded`, `Failed`, `Stopped` or `Evicted`; an eviction in the pod's history while
the workload is `Running` never counts). A run whose `execute` started is harvested
instead, and a pod still `Pending` after its run ended is cancelled again. An index with
`complete: false` (GitHub listed fewer runs than were created) proves no run
absent from it ended: the pass dispatches nothing for a target such a run may hold.

A call of the agent's is not yet an action. `run_on_safe` and `cancel_safe_workload` act in safe-output
jobs after the agent ends, and may refuse or fail; `provision` acts later still, and `execute` starts only
when the pod's runner takes it. A pass reads what happened, never what it asked for. A runner whose pod never started stays offline in
Settings → Actions → Runners until GitHub removes it. A change to the resource configuration,
`run-runner.sh` or `stack.json`'s `aiter_image` takes effect with the next run from `main`.

**Limit who may use the runners.** A one-time runner carries only its random label and is good for one
job; it is registered just before `execute` and only that job names it.

## Change the workflows

Each workflow's source is in `workflows/`; the `.lock.yml` gh-aw compiles from it is in `.github/workflows/`.
Both are committed. After changing a source's front matter or prompt, compile:

```sh
harness/automations/shepherd/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

gh-aw looks for the workflows a source names beside the sources, so the script puts the sources and
`run-on-safe.yml` there while it compiles. `harness/tests/shepherd/test_workflows.py` runs
`--check` where gh-aw is installed. A step written by hand names its action by version tag, and the compiler
writes the tag's commit into the lock. gh-aw v1.2.2 cuts a long prompt into
pieces of some 20 KB, and a piece that starts with an indented line (inside a list item) does not compile:
the error is `could not inspect compiled workflow` at a line of the prompt. Move a sentence so the cut
falls on a line that starts at the margin.

A new kind of work is a new playbook: a page `playbooks/<name>.md`, started from
[`playbooks/example.md`](playbooks/example.md), and a row for it in the table of "Route a request" in
`workflows/shepherd.md`: its name, what a request that fits asks, what does not fit, and the page's path.
`harness/tests/shepherd/test_workflows.py` holds the two to each other. The page has no front matter and
is not compiled: the agent reads it from its checkout of `main` once a request is routed to it, so a
change to a page needs no new lock, and only the table costs every run its words. What a playbook needs of
gh-aw (a safe output, a tool, a step before the agent) is declared in `workflows/shepherd.md`, which all
playbooks share. A playbook with code of its own puts it in `<its name>/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
