# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching: a team member asks in a GitHub issue, a GPU
node does the work, and the results come back as draft pull requests for a person to review and merge. It also
maintains selected shepherd pull requests on request, and upgrades AKLR's stack and releases AKLR every two
weeks. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw).

The canonical workflows are in [`.github/workflows/`](../../../.github/workflows). There are no periodic
scans: [`shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml) brings the shepherd back to a
request on events (see [On events](#on-events)).

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue
`shepherd`, or start the shepherd by hand with the issue's number
(`gh workflow run shepherd.lock.yml -f item_number=<n>`). A label or `item_number` starts a targeted run in
the shepherd's own group.
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), how far (a speedup; the default is AKLR's entry bar) and
limits (loop hours, number of campaigns, a deadline) within the ranges the kernel playbook's `## Task configuration` gives.
For questions, reviews and changes to code or documents, the agent follows the ordinary task playbook.

The agent keeps one comment on the issue, which it rewrites as the request moves. The request's status is a label: `shepherd:running` (a playbook's
work goes on), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-diagnose` (it could not go on, and
the doctor is looking), `shepherd:needs-owner` (the doctor's question for you) or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- While the label `shepherd` is on the issue, the shepherd has not answered yet, or its run failed.
- Closing the issue stops the request: the next pass marks it `done` and starts nothing more; a campaign
  that runs ends by itself. Open pull requests stay. Merging is always a person's.

## Maintaining pull requests

The `shepherd` workflow checks the request and dispatches `maintain-pull-requests` on `main`.
Only the maintenance agent runs. It reads [the maintenance playbook](playbooks/maintain-pull-requests.md)
from `main` before switching to the pull request branch.
The playbook currently handles only open, same-repository pull requests authored by `aklr-shepherd[bot]` and
labeled `upgrade-stack`.

A request comes from one of these sources:

- A new top-level pull request comment that mentions `@aklr-shepherd` anywhere, for example
  `@aklr-shepherd`, `@aklr-shepherd fix the CI failures` or `请 @aklr-shepherd 看一下`. Edited comments and
  review comments do not start it.
- A manual run on `main` with only the `pr` input, e.g. `gh workflow run shepherd.lock.yml -f pr=644`.

The comment author or the person who starts the manual run must be in `SHEPHERD_ALLOWED_USERS`. A comment
author also needs write, maintain or admin permission on the repository. The gate binds the comment by its ID
and checks the comment and bound head again before `safe_outputs` starts. A bare `@aklr-shepherd` or a manual run
maintains the whole pull request; other text narrows the run to what it asks. A question or analysis gets
one reply and no other write. The run repairs CI failures only when the comment asks for it, reading the
bound head's job logs through GitHub's MCP server.

The workflow binds the pull request's current head. The agent reads its reviews, comments and review threads through
GitHub's MCP server, limited to this repository. It installs the trusted `babysit-pr`, `root-cause-fix`,
`tdd` and `upgrade-stack` skills from `main`. gh-aw applies a push first, then replies, body updates and fix
comments that depend on that push, then resolves that depend on their replies. A later push to the pull request
can still race with comments and thread resolutions. Unfixed findings get evidence and stay open. The push's
activation comment and run summary carry the real commit link. It never approves, merges, enables auto-merge,
force-pushes or opens a replacement pull request.

`fortnightly-stack-upgrade` remains the owner of automatic `AKLR-CI` follow-up for these pull requests: it
repairs red runs, writes green-run evidence, marks the pull request ready and sends the green notification. A
maintenance request handles the pull request's current state once and leaves those automatic steps to that
workflow.

## What happens to an issue request

1. **Entry.** A member with write access labels an issue to start `shepherd` for that issue.
   After that, a pass over one request is started by [`shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml)
   when one of its campaigns' runs ends or reaches its queue deadline (see [On events](#on-events)); it calls
   `shepherd.lock.yml` (`workflow_call`) with that request. A run by hand without `item_number` is a pass over
   every request labeled `shepherd:running`: a step of its `pre_activation` job finds a running issue first,
   without an agent, and with none the run ends there. Every pass waits in the shepherd's `queue: max` group,
   so one shepherd run at a time writes the requests' files.
2. **Route.** The agent records `Playbook: <name>` in the issue's file. It reads the
   [kernel playbook](playbooks/optimize-and-deliver-kernels.md) or the
   [ordinary task playbook](playbooks/ordinary-task.md) and follows it in the same run. A request asking
   why the shepherd stopped goes to the doctor through the `shepherd:needs-diagnose` label.
   A later pass uses the recorded route. It replaces the label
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
   read-only MCP server (`.github/workflows/shared/safe-mcp.md`) and picks each run's workspace and pod sizes.
   The run's job `provision`, on `aklr-shepherd`, runs `campaign.py check` and then
   `scripts/safe_launcher.py provision`: it checks the workspace and sizes, registers a one-time runner
   with a random label `shepherd-jit-<12 hex>`, stores its registration in a SaFE secret of its own, and
   starts the one-GPU pod `shepherd-<run id>-<attempt>`, which mounts that secret. After a successful
   launch, `provision` adds the pod's SaFE link to its Actions step summary; that best-effort write never fails
   the job, and `provision` writes nothing to the issue.
   Its job `execute` runs on that label alone, and its job `cleanup` deletes the secret however the run
   ends. `run-on-safe`'s job `publish-track` puts the run's and the pod's links in the `planned` rows of the
   run's targets in the request's comment and marks them `queued`; later passes keep those links.
   A pod `Pending` for more than 6 hours, or `Failed` or `Evicted` before its campaign started, is
   cancelled by one pass and its targets run again only on a later pass that sees the run cancelled before its campaign began and the pod gone or ended.
   [`optimize-and-deliver-kernels/README.md`](optimize-and-deliver-kernels/README.md) says how.
6. **Judge.** `shepherd-wake` starts a pass when the run completes on `main`, however it ended. Before the
   agent of such a pass starts (not of one a label started on a new request, which has nothing to harvest), a step runs `campaign.py collect-results`, which downloads the artifacts of the campaigns of the last days to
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

## On events

The shepherd comes back to a request on events alone, with no periodic scans and no service of its own:
GitHub holds the one queue deadline a run has.

1. Once SaFE has taken a run's pod, `provision`'s launcher dispatches `shepherd-wake.yml` on `main` with the
   inputs `run_id` and `run_attempt` (strings), with the token that registered the runner, which also has
   `Actions` write. `publish-track` then puts the run's and the pod's links in its targets' rows of the
   request's comment.
2. A dispatched wake's job `queue_timeout` is in the environment `shepherd-queue-timeout`, whose 360-minute
   wait timer holds it before any runner takes it (`deployment: false`, so it leaves no deployment record).
   No runner, service or agent waits meanwhile. The run's end (`workflow_run` completed) starts another
   wake at once, which skips that job.
3. `preflight` runs `scripts/wake.py preflight` with no agent: only after a completion, or after a wait that
   succeeded, never past a skipped, failed or cancelled one. It drops stale attempts, requests that have
   lost the `shepherd:running` label, wakes already handled and anything dispatched by a bot other than
   `aklr-shepherd[bot]` or a person without write access. A queue deadline also needs the run's
   `execute` still waiting for its runner, and the wake 6 hours old. The `resume` job then calls
   `shepherd.lock.yml` with `resume_issue`, `resume_run_id`, `resume_attempt` and `resume_reason`
   (`completed` or `queue_timeout`).
4. That pass works on that one request alone. The agent logs the wake's run, attempt and reason, and a
   repeated or late wake changes nothing. A queue deadline whose pod is `Pending`, `Failed` or `Evicted` is
   cancelled; one whose pod is `Running` without its runner is diagnosed (`shepherd:needs-diagnose`). A
   cancelled run's targets run again only once the cancel and the pod's end are confirmed.
5. A pass leaves a request `shepherd:running` only with a run queued, in progress or just dispatched,
   since nothing else brings it back. For the same reason the doctor returns a request to
   `shepherd:running` only while one of its runs is queued or in progress; otherwise it sets
   `shepherd:needs-owner`, and the owner labels the issue `shepherd` again to go on.

A wake's title, `shepherd-wake <run id>-<attempt> <reason>`, is its key and its concurrency group: a
duplicate waits for the first and then drops at `preflight`; wakes of other runs never wait for each other.

## When it stops

The shepherd never asks you: a request it cannot go on with (a target they cannot resolve,
a limit it does not fit, a failure that repeats) gets the label `shepherd:needs-diagnose`, with what stopped it
in the request's file. The **doctor** (`.github/workflows/diagnose-stops.md`) is started by that label, at once,
and by a `main` run of `shepherd`, `shepherd-wake`, `maintain-pull-requests`, `fortnightly-release`,
`fortnightly-stack-upgrade` or `run-on-safe` that ends `failure` or `timed_out`. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A run-triggered pass first filters the run in its `pre_activation` job,
without an agent: a campaign counts once it has failed a second time. A release whose only
failed job is a rejected `approve` is no stop. Otherwise the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool, the request's campaigns with its GitHub tools, and their pods' phases,
events and logs with the same read-only `primus-safe` tools as the shepherd. A cause in
`harness/automations/shepherd/` or `harness/tests/shepherd/` gets one draft pull request. A workflow fix under
`.github/` is protected: the doctor reports it to an owner instead. A cause elsewhere gets a comment, or an
issue titled `[shepherd-doctor]` when no request is involved. Of a
request's status it changes only that: to go on after `shepherd:needs-owner`, fix the cause or edit the issue,
then label it again. A run of the shepherd that failed left
the label `shepherd` on the issue: take it off first, since only putting it on starts the shepherd.

gh-aw v1.2.2 also adds a `workflow_run` guard to `diagnose-stops.lock.yml`: an automatic run starts only when
the completed run is from this repository and that repository is not a fork. A fork gets no automatic doctor
run; in the fork, sweep recent failures by hand with `gh workflow run diagnose-stops.lock.yml --repo <owner>/<repo>`,
or diagnose one request with `gh workflow run diagnose-stops.lock.yml --repo <owner>/<repo> -f issue=<n>`.

## Fortnightly release and stack upgrade

`fortnightly-release` runs every second Friday at 00:00 Beijing time, and `fortnightly-stack-upgrade` runs two
days later on that Sunday at 00:00 Beijing time. A manual release follows the same fortnightly schedule
unless you set `now=true`. Manual stack upgrades and `AKLR-CI` completion runs can run on any day.
Release versions are `v<yy>.<m>.<n>`: year, month, and zero-based count of releases that month (for example,
`v26.12.0`).

| When (Beijing time) | Who | What |
|---|---|---|
| Friday 00:00, every second week | `fortnightly-release` | Starts a full `AKLR-CI` run on `main`, or drafts immediately if one is already green on `main`'s head. |
| When that `AKLR-CI` run finishes | `fortnightly-release` | If green, builds and checks the wheel, drafts GitHub Release `v<yy>.<m>.<n>` with the wheel, the source distribution and `SHA256SUMS`, and writes notes with the model and kernel performance CI measured for that commit. If red, opens an issue labeled `release`. |
| When a reviewer approves | Reviewer (`approve` job), then `publish` | Reads the draft on the Releases page and may edit its notes (not its title, tag or target), then approves `approve` in `release-approval`; `publish` then publishes and tags. |
| Sunday 00:00, two days after Friday's release | `fortnightly-stack-upgrade` | If a newer SGLang, vLLM, or aiter exists, adapts AKLR and opens a draft PR (`upgrade-stack`, `ci:gpu`). |
| Each `AKLR-CI` run on the upgrade PR | `fortnightly-stack-upgrade` | Fixes failures or demotes kernels that no longer qualify. Once green, adds CI evidence, marks the PR ready, and pings reviewers. |

Releases commit nothing to the repository and do not publish to PyPI yet. Rejecting the approval publishes nothing
and starts no doctor (delete the draft, or let the next release replace it); retry a failed `publish` with
"Re-run failed jobs". While a release waits for approval, later runs of `fortnightly-release` wait behind it:
approve or reject it to let them run.
The wheel and the source distribution are signed with where they were built: check a downloaded file with
`gh attestation verify <file> --repo <owner>/<repo>`.
Stack upgrade PRs never block a release; code owners merge them when green. If upstream publishes again before
one is merged, it is closed and a new one is opened from `main`. The upgrade's agent cannot change anything
under `.github/`: a pull request or a push that does is refused, and what a new stack needs there (a check or
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that fails or
times out on `main` starts the doctor.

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
| [`.github/workflows/`](../../../.github/workflows) | Sources and locks of `shepherd` (issues and PR routing), `maintain-pull-requests` (one PR), `diagnose-stops` (failures), and the scheduled and CI-driven `fortnightly-stack-upgrade` and `fortnightly-release`. |
| [`.github/workflows/shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml), [`scripts/wake.py`](scripts/wake.py) | Hand-written: a `run-on-safe` run's end, or its queue deadline after the `shepherd-queue-timeout` environment's wait timer, checked by `wake.py preflight` and resumed as one request's pass of `shepherd.lock.yml`. |
| [`.github/workflows/shared/safe-mcp.md`](../../../.github/workflows/shared/safe-mcp.md) | Primus-SaFE's read-only MCP server, how agents read it, and its `## Resource configuration`: `allowed_workspaces`, `defaults` and `limits` for `cpu`, `memory_gi`, `shared_memory_gi`, `ephemeral_storage_gi` and `timeout_minutes`, and `max_concurrent`. Every pod is a `PyTorchJob` with one MI355X GPU, fixed in code; its image is `stack.json`'s `aiter_image`, and the launcher's API origin comes from the MCP URL. The shepherd and the doctor have it in their prompts; `safe_config.py` reads its resources for `safe_launcher.py`. |
| [`scripts/safe_config.py`](scripts/safe_config.py), [`scripts/safe_launcher.py`](scripts/safe_launcher.py), [`scripts/start_jit_runner.sh`](scripts/start_jit_runner.sh) | `safe_config.py` names the pod sizes (`RESOURCE_FIELDS`) and reads the resource configuration; only its `safe_origin` parses the frontmatter, with PyYAML imported there, so `campaign.py` and the pods need no PyYAML. `run-on-safe`'s job `provision` runs the launcher to check the call, register a one-time runner, store its secret and start its pod, undoing each step when a later one fails; its job `cleanup` runs it to delete the secret; the safe-output job `cancel-safe-workload` runs it to delete the exact pod of a run attempt; `start_jit_runner.sh` is what the pod runs. |
| [`playbooks/`](playbooks) | Each agent reads its task instructions from `main`. The kernel playbook also defines campaign limits under `## Task configuration`. [`example.md`](playbooks/example.md) is a template for issue playbooks. |
| [`optimize-and-deliver-kernels/`](optimize-and-deliver-kernels) | The kernel playbook's own code, and its `README.md` on how a campaign runs and what it returns: `campaign.py` (checks a campaign, fetches what campaigns returned) and `campaign/` (what a campaign runs, with its agent's prompt `campaign.md`). |
| [`.github/workflows/run-on-safe.yml`](../../../.github/workflows/run-on-safe.yml) | The campaign's workflow, written by hand: it has no agent of gh-aw's. `provision` checks the call and starts the pod, `execute` runs the campaigns on its one-time runner, `cleanup` deletes the runner's secret, and `publish-track` puts the run's and the pod's links in its targets' rows of the request's comment. `provision` dispatches the run's queue deadline to `shepherd-wake` and links a started pod in its step summary; `shepherd-wake` also handles completion. |
| [`.github/workflows/shared/run-on-safe.md`](../../../.github/workflows/shared/run-on-safe.md) | Grants the issue agent the `run_on_safe` and `cancel_safe_workload` tools, each at most 32 calls a pass. The kernel playbook decides when to use them and how to choose a workspace. |
| [`scripts/pr_maintenance.py`](scripts/pr_maintenance.py) | Checks the requester and the pull request for `shepherd` and `maintain-pull-requests`. Maintenance and stack upgrades share the checks in `.github/workflows/shared/code-lint.md`. |
| [`scripts/release.py`](scripts/release.py) | What the two fortnightly workflows run without a model: which phase a run is in, the build, the draft, the report, the publishing. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it) and `ci:gpu`, and a GitHub App installed on it with issues, pull requests, contents,
actions and administration write. Safe outputs act as the App. A campaign clones the repository anonymously over HTTPS.
Then:

- **The environment `shepherd`** (Settings → Environments) is the preferred home for the shepherd's secrets
  and variables, as `bot`, `agentx-bot` and `e2e-perf-bot` hold those of the other workflows: every job that
  reads one names it (`environment: {name: shepherd, deployment: false}`, so a run leaves no deployment
  record). Repository secrets with the same names also work; an environment secret overrides one. Limit its
  deployment branches to `main`. Give it no required reviewers and no wait timer: one run has several jobs
  in the environment, and each would wait.
- **The environment `shepherd-queue-timeout`** holds a run's queue deadline: give it a 360-minute wait
  timer, deployment branches limited to `main`, no required reviewers, and no secrets or variables. Only
  `shepherd-wake`'s job `queue_timeout` names it, with `deployment: false`. Create it before the first
  campaign: GitHub makes a missing environment anew, without the timer, on first use, and `preflight` then
  refuses the early wake. On GitHub Free, Pro and Team a wait timer needs a public repository; a private
  one needs GitHub Enterprise.
  - Secrets, in the environment or the repository: `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
    the campaigns), `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SAFE_API_KEY` (a Primus-SaFE API key of an
    account that may read, start and delete workloads in `allowed_workspaces`, and create and delete its own
    general secrets; the pods and secrets are that account's).
    `shepherd-wake` passes exactly these three named secrets to `shepherd.lock.yml`, not `secrets: inherit`.
  - Variables: `SHEPHERD_ALLOWED_USERS` (a JSON list of logins for PR maintenance),
    `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL` (the model gateway's
    URL for a campaign). `SHEPHERD_SAFE_CA`, optional: the PEM chain of the CA that signs SaFE's certificate,
    when the system's trust lacks it. The MCP gateway trusts SaFE with it (`ca-cert-file` in
    `.github/workflows/shared/safe-mcp.md`, whose step writes it, or the system's bundle without it); `safe_launcher.py`, in
    `provision`, `cleanup` and `cancel-safe-workload`, adds it to the system's trust for SaFE's calls alone,
    never GitHub's.
- **The App's tokens.** `run-on-safe`'s `provision` job mints a token with only repository
  `Administration` write, to register runners, and `Actions` write, to dispatch the run's queue deadline to
  `shepherd-wake`. The safe-output job `cancel-safe-workload` mints a separate token with `Actions` write,
  and `publish-track` one with `Issues` write. Install these permissions on the App. See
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

The model gateway's URL is not a variable: `.github/workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

### Check a deployment

Before the first real dispatch, and after a change to the SaFE account, the image or the runners:

1. On each `aklr-shepherd` runner, `python3 -I -c 'import yaml'` succeeds.
2. `SHEPHERD_APP_PRIVATE_KEY`, `SHEPHERD_SAFE_API_KEY` and `SHEPHERD_LLM_API_KEY` are each set in the
   `shepherd` environment or as repository secrets; in a fork, repository secrets are enough.
3. As the SaFE account, create a general secret with a dummy `jitconfig` (no registration), and a
   one-GPU pod in an allowed workspace, image `aiter_image`, that mounts it and only lists
   `/etc/secrets`. Check that the file is at `/etc/secrets/<secret id>/jitconfig`, that the pod's spec
   and `entryPoints` carry no secret, and that after `start_jit_runner.sh`'s restriction `nobody` cannot read
   it. Delete the pod and the secret, and check both are gone.
4. In a shepherd run, the agent's network log shows `global.primus-safe.amd.com` blocked, and its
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
`ghcr.io/actions/actions-runner` with `gh`, `jq`, coreutils `timeout`, `python3`, PyYAML for that `python3` (found under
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
`.github/workflows/shared/safe-mcp.md` lists, and writes nothing there.

- **`run_on_safe`** is gh-aw's `dispatch-workflow` to `run-on-safe` on `main`. When a pass labels a
  request `shepherd:running`, the dispatches depend on that `replace_label`. The run's `provision` job
  (one at a time, `main` only) runs `campaign.py check` with `SHEPHERD_INPUTS_JSON` before spending anything,
  then `safe_launcher.py provision`: a workspace of `allowed_workspaces`, every size within `limits`,
  fewer than `max_concurrent` pods; a one-time runner `shepherd-jit-<12 hex>` in the default runner group;
  a general secret of the SaFE account with the registration as `jitconfig`; the pod
  `shepherd-<run id>-<attempt>` (`stack.json`'s `aiter_image` on `main`, entry point
  `scripts/start_jit_runner.sh`, the secret mounted). A step that fails removes what the steps before it made.
  Its outputs `runner_label`, `workload_id` and `secret_id` go to `execute` and `cleanup`; `cleanup`
  deletes the secret after `execute`, however it ended.
- **`cancel_safe_workload`** takes `workload_id`, `run_id`, `attempt` and `reason`. Its job runs only when
  threat detection's verdict is `success`. It acts only when the
  pod's `displayName` is exactly `shepherd-<run_id>-<attempt>` in an allowed workspace and that attempt
  is the run's latest and its one `execute` job was never taken by a runner. It cancels the GitHub run first;
  the pod is deleted only after that attempt is `completed` with conclusion `cancelled`, `execute` is still
  untaken, and SaFE still shows the same pod and workspace. An attempt not yet terminal leaves the pod for a later pass.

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
`start_jit_runner.sh` or `stack.json`'s `aiter_image` takes effect with the next run from `main`.

**Limit who may use the runners.** A one-time runner carries only its random label and is good for one
job; it is registered just before `execute` and only that job names it.

## Change the workflows

Each workflow's source, its shared imports and its `.lock.yml` are in `.github/workflows/`, and all are
committed. After changing a source's front matter or prompt, compile with gh-aw v1.2.2:

```sh
gh aw compile --no-check-update
```

The `gh-aw-compile` pre-commit hook runs the same command for changes to these sources, `run-on-safe.yml` or
`.github/aw/`. In gh-aw sources, hand-written steps name actions by version tag and the compiler writes each
tag's commit into the lock. `run-on-safe.yml` is not compiled, so it pins commit SHAs itself. gh-aw v1.2.2 cuts a long prompt into
pieces of some 20 KB, and a piece that starts with an indented line (inside a list item) does not compile:
the error is `could not inspect compiled workflow` at a line of the prompt. Move a sentence so the cut
falls on a line that starts at the margin.

A new kind of issue request needs a playbook: a page `playbooks/<name>.md`, started from
[`playbooks/example.md`](playbooks/example.md), and a row for it in the table of "Route a request" in
`.github/workflows/shepherd.md`: its name, what a request that fits asks, what does not fit, and the page's path.
`harness/tests/shepherd/test_workflows.py` holds the two to each other. The page has no front matter and
is not compiled: the agent reads it from its checkout of `main` once a request is routed to it, so a
change to a page needs no new lock, and only the table costs every run its words. What a playbook needs of
gh-aw (a safe output, a tool, a step before the agent) is declared in `.github/workflows/shepherd.md`, or its imports. PR maintenance declares its own tools and write targets in
`.github/workflows/maintain-pull-requests.md`. A playbook with code of its own puts it in `<its name>/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
