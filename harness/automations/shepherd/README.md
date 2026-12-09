# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, Primus-SaFE workloads run the optimization, and
what passes comes back as draft pull requests. A person reviews and merges them. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw), and uses gh-aw's own features wherever one
exists.

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue
`shepherd`, or start the foreman by hand with the issue's number
(`gh workflow run foreman.lock.yml -f item_number=<n>`).
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), how far (a speedup; the default is AKLR's entry bar) and
limits (loop hours, number of workloads, a deadline) within the ranges of [`RESOURCES.md`](RESOURCES.md). A
request no playbook does (a question, a review, a change to code or documents) is an ordinary task, which the
foreman does itself.

The agents talk to you in comments on the issue. The request's status is a label: `shepherd:running` (a playbook
works on it), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-owner` (a question for you)
or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- Closing the issue stops the request: the next timed pass stops its workloads and marks it `done`. Open pull
  requests stay. Merging is always a person's.

## How a request runs

1. **Entry.** The **foreman** (`workflows/foreman.md`) is triggered by the label (`label_command`, which removes
   the label again), for members only (`roles`). Its agent reads the issue and chooses a **playbook**, a workflow
   for one kind of work, by the `description` each declares in its front matter: `optimize-and-deliver-kernels`
   or the doctor, `diagnose-stops`. For the kernel playbook it sets `shepherd:running` (`replace-label`); a
   request for the doctor is not marked running, so the hourly kernel playbook does not pick it up. It
   comments its choice (`add-comment`) and starts the playbook with the issue's number (`dispatch-workflow`).
   When none fits it does the request itself and opens a draft pull request (`create-pull-request`).
2. **State.** Each request has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared by
   all three workflows): the text as labeled, the gate, the plan, the workloads, the pull requests and a log.
   Agents read and write it; nothing is counted from it.
3. **Gate.** The kernel playbook's agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It comments the gate and asks for a workload at once.
4. **Workload.** The agent reads SaFE through SaFE's MCP server, with read tools only, picks a workspace with a
   free node (`crusoe-hyperloom-dev` or `crusoe-primus-turbo-dev`) and asks for a **workload** with the safe output
   `start_workload`: the issue, the workspace and the **campaigns**, one per GPU. A job with no agent runs
   `optimize-and-deliver-kernels/workload.py start`, which checks the request against `RESOURCES.md` and the
   issue's workloads on SaFE, and creates the workload from the configured image, GPUs and entry command. In the
   pod, each campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked
   by a script in a clone with no model access. The pod holds no GitHub credential: it clones the repository
   anonymously, and at the end prints, per campaign, one framed block to its log (a begin line with the
   campaign and a sha256, the base64 of a tar.gz with `result.json`, the log tail and the patch of the
   campaign's commits, an end line). A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: the pod starts from that branch's tip and returns only what it adds.
5. **Judge.** The playbook runs every hour while an issue is labeled `shepherd:running` (`schedule` with
   `skip-if-no-match`). Before its agent starts, a step runs `workload.py results`, which downloads the logs of
   the shepherd workloads that ended lately, checks each block's sha256 and unpacks it to
   `/tmp/gh-aw/agent/shepherd-results/` with an `index.json`. The agent reads that as data, judges each
   campaign against the gate and keeps **one branch and one draft pull request per target**,
   `shepherd/<issue>-<slug>`: the first round with a verified gain applies its patch and opens the pull
   request (`create-pull-request`, the branch keeps its name); each later round with a gain adds its patch to
   the same pull request (`push-to-pull-request-branch`). A pull request below the gate stays a draft and says
   how far it is. What the rounds learned goes into the target's pull request, or into a pull request of its
   own that changes only the kernel optimization book. A pull request that changes a kernel gets the label
   `ci:gpu`, its GPU CI being the independent check; one of knowledge alone does not.
6. **Finish.** When nothing is left, the agent comments the outcome and sets `shepherd:done`, or `idle` when more
   could still pay; `stop_workload` stops a workload that should not go on.

The agents hold no key and write only through gh-aw safe outputs. The SaFE key is only in the `start_workload`
and `stop_workload` jobs, the playbook's `results` step and the MCP gateway's request header. No GitHub
credential reaches a pod.

## When it stops

The **doctor** (`workflows/diagnose-stops.md`) is started by `workflow_run` whenever a run of the foreman or the
kernel playbook fails, and by the foreman when a request asks why another stopped. It reads the failed run's logs
with the `agentic-workflows` tool and the request's workloads through SaFE's MCP server. A cause in the shepherd's
own files (`harness/automations/shepherd/`, `harness/tests/shepherd/`) gets one draft pull request; a cause
elsewhere gets a comment, or an issue titled `[shepherd-doctor]` when no request is involved. It changes no
label: to go on, fix the cause or edit the issue, then label it again.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The foreman and the two playbooks, compiled to `.github/workflows/`. `shared/shepherd.md` is the engine, tools, App and the request's file, all three import it; `shared/comments-style.md` is how they comment; `shared/safe-mcp.md` is SaFE's MCP server, which the playbooks import. |
| [`RESOURCES.md`](RESOURCES.md) | The workload's image, size and secrets, and the limits `workload.py` checks. |
| [`optimize-and-deliver-kernels/`](optimize-and-deliver-kernels) | The kernel playbook's own code: `workload.py` (a request's workload on SaFE) and `campaign/`, what a workload runs in its pod, with its agent's prompt `campaign.md`. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the workflows. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it) and `ci:gpu`, and a GitHub App installed on it with issues, pull requests, contents
and actions write. Safe outputs act as the App, and the playbooks let its bot `aklr-shepherd[bot]` start them
(`on.bots`). The repository must be readable without credentials: a pod clones it anonymously over https.
Then:

- **Secrets.** `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents),
  `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SAFE_API_KEY`: a Primus-SaFE API key, for now the owner's personal
  one. It creates and stops workloads in `start_workload` and `stop_workload`, downloads ended workloads' logs
  in the playbook's `results` step, and reads SaFE for the agents through the MCP gateway. In both
  `crusoe-hyperloom-dev` and `crusoe-primus-turbo-dev` it must be allowed to list, read, create and stop workloads and to
  download their logs: every list names its workspace.
- **Variables.** `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_SAFE_HOST`, SaFE's host name alone
  (the workflows reach it at `https://<host>`, adding `/api/v1/safe-mcp/mcp` for MCP; `workload.py` adds `/api/v1`). The runner and the MCP
  gateway must reach it, and the runner the storage SaFE's log download redirects to. `SHEPHERD_SAFE_CA`,
  only when a private CA signs SaFE's certificate: that CA's chain as PEM. `workload.py` adds it to the
  system's trust, and the MCP gateway trusts SaFE with it (`ca-cert-file` in `shared/safe-mcp.md`).
- **The SaFE secret**, in both `crusoe-hyperloom-dev` and `crusoe-primus-turbo-dev`, a general secret the workloads mount
  read-only at `/etc/secrets/<name>/`: `shepherd-model` (`job.model_secret`) with the files `ANTHROPIC_API_KEY`
  and `ANTHROPIC_BASE_URL`, the model gateway a campaign calls.
- **The image** (`job.image`) has `git`, `tar`, `base64`, `awk` and `python3`: the pod clones, packs and
  prints its results with them.
- **Nothing running.** Merge a change to the shepherd when no shepherd workload is `Pending` or `Running` and
  no request is `shepherd:running`: a pod started under the old design returns its results in a form the new
  one does not read.

The model gateway's URL is not a variable: `workflows/shared/shepherd.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners. It must reach GitHub, SaFE and the model gateway.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox and MCP gateway with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3` and `iptables` added, and an entrypoint that starts
the inner Docker, registers the runner once and runs it. A job installs nothing, so a new dependency goes into
the image before the workflow that needs it merges.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker aklr-shepherd-runner
```

Run two of them, so the doctor or the foreman does not wait for a playbook's run. The entrypoint gives a runner
its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`, its own volume
`aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`. Stop a container
with `docker stop`, not `docker rm -f`, or GitHub holds the runner's session for a while.

## Change the workflows

Each workflow's source is in `workflows/`; the `.lock.yml` gh-aw compiles from it is in `.github/workflows/`.
Both are committed. After changing a source's front matter or prompt, compile:

```sh
harness/automations/shepherd/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

The foreman's `dispatch-workflow` needs its targets' locks where gh-aw looks for them beside the sources, so the
script compiles the playbooks first and the foreman after. `harness/tests/shepherd/test_workflows.py` runs
`--check` where gh-aw is installed. A step written by hand names its action by version tag, and the compiler
writes the tag's commit into the lock.

A new kind of work is a new playbook: every workflow source lying flat in `workflows/` other than the entry,
`foreman.md`, is one (`shared/` holds fragments). Add it to the foreman's `dispatch-workflow.workflows` and the
doctor's `workflow_run.workflows`. It is started with the input `issue`, lets the App start it (`on.bots`), and
declares itself as an agent skill does, with the front matter's `name` (its file's name) and `description`: in
the third person, what it does, then "Use when ..." with the requests it is for. The foreman reads those two
fields and nothing else of it. A playbook with code of its own puts it in `<its name>/`.
