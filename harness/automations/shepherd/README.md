# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, campaigns on an MI355X node run the optimization, and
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
limits (loop hours, number of campaigns, a deadline) within the ranges of [`RESOURCES.md`](RESOURCES.md). A
request no playbook does (a question, a review, a change to code or documents) is an ordinary task, which the
foreman does itself.

The agents talk to you in comments on the issue. The request's status is a label: `shepherd:running` (a playbook
works on it), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-owner` (a question for you)
or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- Closing the issue stops the request: the next pass marks it `done` and starts nothing more; a campaign
  that runs ends by itself. Open pull requests stay. Merging is always a person's.

## How a request runs

1. **Entry.** The **foreman** (`workflows/foreman.md`) is triggered by the label (`label_command`, which removes
   the label again), for members only (`roles`). Its agent reads the issue and chooses a **playbook**, a workflow
   for one kind of work, by the `description` each declares in its front matter: `optimize-and-deliver-kernels`
   or the doctor, `diagnose-stops`. For the kernel playbook it sets `shepherd:running` (`replace-label`); a
   request for the doctor is not marked running, so the kernel playbook's passes do not pick it up. It
   comments its choice (`add-comment`) and starts the playbook with the issue's number (`dispatch-workflow`).
   When none fits it does the request itself and opens a draft pull request (`create-pull-request`).
2. **State.** Each request has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared by
   all three workflows): the text as labeled, the gate, the plan, the campaigns, the pull requests and a log.
   Agents read and write it; nothing is counted from it.
3. **Gate.** The kernel playbook's agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It comments the gate and starts the campaigns at once.
4. **Campaign.** The agent starts one **campaign** per target with `dispatch-workflow`: a run of the
   hand-written workflow `shepherd-campaign`, with the issue, the schema and a few plain inputs. Its job runs
   on a just-in-time runner on a Spur node, one runner per GPU. A script,
   `optimize-and-deliver-kernels/campaign.py check`, checks the inputs against `RESOURCES.md` and the issue;
   then the job starts a container with no privilege, no host mount and no Docker socket, in which the
   campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked by a
   script in a clone with no model access. The job keeps `result.json`, the log tail and the patch of the
   campaign's commits as the run's artifact. A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: it starts from that branch's tip and returns only what it adds.
5. **Runners.** Nothing holds a node while no campaign needs one. After each pass, the playbook's job
   `runners` registers a one-time runner for each campaign that waits and asks Spur for a node when none
   takes them; the node runs one runner per GPU, a new one after each campaign, and leaves when it is idle.
   [`RESOURCES.md`](RESOURCES.md) says how.
6. **Judge.** A campaign's run ends by starting a pass of the playbook (`workflow_dispatch`, as the App);
   passes queue behind one another (`concurrency` with `queue: max`), and one also runs every hour while an
   issue is labeled `shepherd:running` (`schedule` with `skip-if-no-match`). Before its agent starts, a step
   runs `campaign.py results`, which downloads the artifacts of the campaigns of the last days to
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

The agents hold no key and write only through gh-aw safe outputs. The Spur key is only in the playbook's job
`runners`, and opens one command on the login node. The token that registers runners is made in that job
and stays there: Spur gets registrations, each good for one job. A campaign's container gets the model gateway's key and nothing of GitHub
or Spur.

## When it stops

The **doctor** (`workflows/diagnose-stops.md`) is started by `workflow_run` whenever a run of the foreman or the
kernel playbook fails, and by the foreman when a request asks why another stopped. It reads the failed run's logs
with the `agentic-workflows` tool and the request's campaigns with its GitHub tools. A cause in the shepherd's
own files (`harness/automations/shepherd/`, `harness/tests/shepherd/`) gets one draft pull request; a cause
elsewhere gets a comment, or an issue titled `[shepherd-doctor]` when no request is involved. It changes no
label: to go on, fix the cause or edit the issue, then label it again.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The foreman and the two playbooks, compiled to `.github/workflows/`. `shared/shepherd.md` is the engine, tools, App and the request's file, all three import it; `shared/output-style.md` is how they comment. |
| [`RESOURCES.md`](RESOURCES.md) | The node, the campaign's image and the limits `campaign.py` checks; how a campaign runs and what it returns. |
| [`optimize-and-deliver-kernels/`](optimize-and-deliver-kernels) | The kernel playbook's own code: `campaign.py` (checks a campaign, fetches what campaigns returned), `campaign/` (what a campaign runs in its container, with its agent's prompt `campaign.md`) and `spur-runners/` (one-time runners for the campaigns on Spur nodes: `register.py` and `provision.py` register them and ask for a node, `run-node.sh` and `run-card.sh` run them on it). |
| `.github/workflows/shepherd-campaign.yml` | The campaign's workflow, written by hand: it has no agent of gh-aw's. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the workflows. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it) and `ci:gpu`, and a GitHub App installed on it with issues, pull requests, contents
and actions write. Safe outputs act as the App, and the playbooks let its bot `aklr-shepherd[bot]` start them
(`on.bots`). The repository must be readable without credentials: a campaign's container clones it anonymously over https.
Then:

- **Secrets.** `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
  the campaigns), `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SPUR_SSH_KEY`, the private key the playbook's
  job `runners` reaches Spur's login node with.
- **Variables.** `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL`, `SHEPHERD_LLM_BASE_URL` (the model gateway's URL
  for a campaign), `SHEPHERD_SPUR_HOST` (`<user>@<login node>`), `SHEPHERD_SPUR_KNOWN_HOSTS` (the login
  node's host key, as a `known_hosts` line) and `SHEPHERD_RUNNER_GROUP` (the organization's runner group
  for the campaigns' runners; leave it unset on a personal fork).
- **The App's permission to register runners.** With `SHEPHERD_RUNNER_GROUP`: the organization permission
  "Self-hosted runners: write", and a runner group of that name limited to this repository and to
  `shepherd-campaign.yml@refs/heads/main`. Without it: the repository permission "Administration: write".
- **Spur.** In the account's home on the login node, which the nodes share: `~/.shepherd/provision.py`,
  `~/.shepherd/run-node.sh` and `~/.shepherd/run-card.sh`, copies of the files in
  `optimize-and-deliver-kernels/spur-runners/`, copied again after a change to them, when no node job runs
  (a node reads the scripts from this home while it runs); and the key's line in `~/.ssh/authorized_keys`,
  limited to that one command
  (`from="<the runner's address>",command="python3 $HOME/.shepherd/provision.py",restrict`). The account
  keeps no GitHub login on Spur. A node needs `docker`, `curl` and `tar`, and must reach GitHub, the image's registry and the model
  gateway.
- **The image** (`campaign.image`) has `git`, `curl` and `python3`.
- **Nothing running.** Merge a change to the shepherd when no campaign is `queued` or `in_progress` and no
  request is `shepherd:running`: a campaign started under the old design returns its results in a form the
  new one does not read.

The model gateway's URL is not a variable: `workflows/shared/shepherd.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners. It must reach GitHub, Spur's login node and the model gateway. A campaign's job runs
elsewhere: on the just-in-time runners of a Spur node, labeled `shepherd-campaign`.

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

A `dispatch-workflow` needs its targets where gh-aw looks for them beside the sources, so the script puts
the sources and `shepherd-campaign.yml` there while it compiles. `harness/tests/shepherd/test_workflows.py` runs
`--check` where gh-aw is installed. A step written by hand names its action by version tag, and the compiler
writes the tag's commit into the lock.

A new kind of work is a new playbook: every workflow source lying flat in `workflows/` other than the entry,
`foreman.md`, is one (`shared/` holds fragments). Add it to the foreman's `dispatch-workflow.workflows` and the
doctor's `workflow_run.workflows`. It is started with the input `issue`, lets the App start it (`on.bots`), and
declares itself as an agent skill does, with the front matter's `name` (its file's name) and `description`: in
the third person, what it does, then "Use when ..." with the requests it is for. The foreman reads those two
fields and nothing else of it. A playbook with code of its own puts it in `<its name>/`.
