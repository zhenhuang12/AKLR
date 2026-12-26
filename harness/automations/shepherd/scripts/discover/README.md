# discover: what AKLR could take over in a sample

From one profiler sample of a served model, list the places where AKLR could take over the framework's own GPU work:
which call, which contract, how much of the step it is at most, and why. No patch is written, no kernel is built and
nothing runs on a GPU.

```
sample ──> evidence pack ──> agents' answers ──> checker ──> independent review ──> ranked lists
           evidence/         run.py              campaign/check   run.py            campaign/rank
```

The programs refuse instead of guessing. A sample that misses something is turned away with what would supply it, and a
conclusion the checker or the review does not take is reported as not decided.

## Try it without a GPU or a model

For an end-to-end run, use a trusted Git checkout that includes the [ranker](https://github.com/zhenhuang12/AKLR/pull/182),
[checker](https://github.com/zhenhuang12/AKLR/pull/185) and [evidence builder](https://github.com/zhenhuang12/AKLR/pull/186).
The independent workflow branch can run the intake and reply tests without those components.

Packing and checking a sample import AKLR's contracts, so this needs Python 3.12 on Linux with PyYAML, pydantic and torch
(the CPU build does). Where one is missing, the command says which and stops before it writes anything.

```bash
python -m pip install pyyaml packaging numpy pytest pydantic==2.13.4
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=harness/automations/shepherd/scripts
out=$(mktemp -d)
python -m discover.demo --out "$out/demo"
```

It writes a small synthetic sample (invented kernels and timings) with a decode and a prefill window, takes a request
from an issue body (`demo/issue.md`), runs the whole path for both and writes the reply to
`$out/demo/simulation/issue/`.
`simulation/steps.md` says of each step whether it ran for real or what stood in for it.

No model is asked: `demo/answers.py` writes stand-in answers from the sample's evidence pack into
`$out/demo/answers/`, so there are no stored answers to go stale, and it stops where the tree given with
`--tree` no longer bears one out. One conclusion is wrong on purpose, for the review to turn down and the second round
to answer. To see a run that does not finish, remove one file from a copy of those answers and give the copy with
`--replay`: the run names the missing answer and the reply says it is not completed. `--models` asks real models instead.

The tests of the whole path are apart from the other shepherd tests, which need only pytest and PyYAML. With the
packages above and pytest installed:

```bash
python -m pytest -v -rs harness/tests/shepherd/test_discover_chain.py
```

Where one is missing they are skipped and say which. They take a few minutes, most of it packing the sample.

## What it needs

- Linux, Python 3.12, and the Python dependencies of the AKLR tree: its contracts are imported.
- An AKLR checkout **you trust**, given as `--tree`. Its Python is run. A path that a sample or a pack names is never
  imported.
- The source of the framework (the directory that holds `sglang/` or `vllm/`) and of AITER (holds `aiter/`), as they
  were served when the sample was taken.
- A sample. `evidence/README.md` says which layouts are read and what refuses one.
- For real models: the `claude` command on `PATH`, and the model service in `ANTHROPIC_BASE_URL` and
  `ANTHROPIC_API_KEY` (or `MODEL_BASE_URL` and `MODEL_API_KEY`). `DISCOVER_MODEL` picks another model than the default,
  `claude-opus-5-6`. `budget.json` limits the requests and tokens of one run.
- For real models also: Landlock ABI 3 or later, `unshare` with user, network and process namespaces, and `setpriv`.

## Run it on a sample

```bash
export PYTHONPATH=harness/automations/shepherd/scripts
python3 -m discover.local --capture <sample directory> --framework-source <framework source> \
    --tree <AKLR checkout> --out <new directory>
```

`--aiter-source` is `<sample>/sources/aiter` unless given. `--phase prefill|decode` reads one phase. The results:

| Path under `--out` | What |
|---|---|
| `run/overview.md` | the questions of all phases in one table |
| `run/<phase>/rank/report.md` | each question with its call stack, arguments, reason, cost and risk |
| `run/<phase>/rank/ranked.json` | the same as data: `reuse`, `kernel`, `check`, `hold`, `low` |
| `run/run_record.json` | what ran: model, inputs, tokens used, and what a person did (`--manual`) |
| `job.json` | the stage the run reached and, if it stopped, why |

`reuse` and `kernel` can be handed to someone. `check` cannot yet: a kernel exists, and its error has not been compared
with the native one. Pass that comparison with `--compared` (format: `campaign/rank/README.md`).

`--replay <directory>` reads recorded answers, `<phase>/logs/<kind>/<name>.answer`, instead of asking a model. Those are
the files a real run leaves under `run/<phase>/logs/`.

## From an issue

The reply on the issue keeps what can be handed out apart from what has to be compared first, and each phase's report
follows as a comment of its own. A rerun rewrites the same comments, and withdraws the report of every phase it wrote
none for, so that an earlier list never stands beside a run that did not finish. Only comments that the workflow's own
account wrote are touched.

One file leaves the runner, `reply.json` (`reply.py`): what the reply shows, with paths made relative and addresses,
host names, the names of trace files and what looks like a key taken out. It holds lists and reports only of a run
that finished: of one that stopped, or that has a phase with no readable list, it says where and why, and what the
completeness gate found missing. An error's text is not passed on. The pack,
the records of the run and what the job printed stay on the runner. That scrubbing works by patterns: it does not turn a
sample you must keep private into one you may publish. In a public repository the comments, the artifact and the
workflow's log are public, and GitHub writes a self-hosted runner's name and paths into that log.

To try the path locally, with files in place of GitHub:

```bash
python3 -m discover.simulate --issue issue.md --capture <sample> --framework-source <framework source> \
    --tree <AKLR checkout> --out <new directory> [--replay <recorded answers>]
```

To turn it on in a repository (`workflows/discover-campaign.yml`, off by default):

1. A self-hosted runner that meets the needs above and keeps the samples.
2. A file on that runner that lists them. A request names a sample by its id and can name no path (`new` is not an id: see below):

   ```json
   {"samples": [{"id": "glm-sglang-1", "workload": "<model>/<target>/<framework>/<workload>", "concurrency": 48,
                 "capture": "/data/samples/1", "sha256": "/data/samples/1.sha256",
                 "tree": {"path": "/data/aklr"}, "sglang": {"path": "/data/sglang"}, "aiter": {"path": "/data/aiter"}}]}
   ```

   `sha256` is the output of `sha256sum` over every file of the sample, with paths relative to it. Optional: `phases`,
   `aiter_stack`, `compared`, `kind`.
3. Repository variables `DISCOVER_ENABLED=true`, `DISCOVER_RUNNER=<runner label>`, `DISCOVER_SAMPLES=<that file>`, and
   optionally `DISCOVER_MODEL` and `DISCOVER_KEEP` (a directory on the runner that keeps each run's records and log;
   without it they go with the job's temporary directory).
4. Secrets `DISCOVER_MODEL_BASE_URL` and `DISCOVER_MODEL_API_KEY`.

Then open an issue from the template "AKLR framework opportunities", or comment:

```
/aklr-discover
workload: <model>/<target>/<framework>/<workload>
concurrency: 48
sample: <id>
```

Only someone who can write to the repository gets a run. A request from a pull request or a fork gets none.

## A new sample (`sample: new`)

A request can ask for the sample to be taken: `sample: new`, and `again: yes` to take one although the same measurement
is kept. It is off. Turning it on needs the repository variables `DISCOVER_NEW_SAMPLES=true` and
`DISCOVER_NEW_SAMPLE_CONFIG`, a file on the runner (its form is at the head of `new_sample.py`) that names the AKLR
checkout the server is built from, the directory of the kept samples, a provider of machines (`provider.py`) and three
programs: the dependency preflight, the sampling and admission. The list of `DISCOVER_SAMPLES` has to be writable by the
job.

The run plans from the recipe in the tree and uses a kept sample where there is one. Otherwise it runs the preflight,
asks for one machine, samples on it, stops it and looks that it is gone, runs admission, keeps the sample read-only and
analyses it. A step that does not pass ends the run: nothing is kept of a sample that admission turned down, and no part
of a result is posted. The reply says where it stopped and whether the machine was seen to be gone; where it was not, it
says so and does not say "deleted". The job's time limit (`limits_s.total` of the configuration) has to stay below the
workflow job's.

**What has to be shown** is listed in `verdicts.py`, and nowhere else. The preflight and admission pass only where the
program ends with 0 and its document holds all of it; a missing, repeated or unnamed check, an `ok` that is not `true`,
a document of another shape, or one that does not name the files of this run by their sums, is a stop.

- Preflight (`dependency-preflight/1`): `verdict` pass or partial, `verified.{image,aiter,plugin,server_params}.ok`,
  `request_file_sha256` of the request this run wrote, and `weights.status` present, deferred or not_named. No machine is
  asked for otherwise. Where it says they are present, `weights.repos` has to name each repository's licence, or the
  runner's owner to have accepted it (`preflight_request.accepted_licenses`). Where the weights were deferred or not
  named, the runner's `weights` program looks for them on the machine before anything is sampled. It prints what
  `preflight.py weights` prints, and sampling goes on only where it ends with 0 and each repository's line names a licence
  or the owner accepted the repository. A refusal for the licence, by the check's document or by the look, is said to be
  the licence's. A licence is read as identifiers with commas between them (`mit`, `apache-2.0, mit`), none of them a
  word such as `other`, `unknown` or `null`; written any other way it is not read.
- Admission (`sample-admission/1`): `verdict` pass; the checks `sample_present`, `baseline_present`, `capture_check`,
  `lost_kernels`, `disturbance_gate`, `step_time` and `route_record` once each; `capture_sums_sha256`, the sum of the list
  of sums of `capture/`; and `step_time_sha256` of `step_time.json`, whose `usable` is true and whose
  `share_denominator_ms` (and `prefill_denominator_ms`, where given) is a positive time.

**A kept sample** has an id computed from the workload, the concurrency, the AKLR commit, the image's digest, the AITER
stack, the recipe's sum, the provider of machines, whether it is a rehearsal's and the sums of the capture, of `step_time.json` and of `admission.json`. The same capture with
any of these different is kept as another sample, with its own record; an earlier record is never handed out for it. A
request is answered from a kept sample only where all but the sums are the same as the plan's (the newest such one), only
after its sums have been taken again (a sample changed since it was sealed stops the run, for the runner's owner to look
at), and only while its sealed admission record still holds every check listed now: one that does not is passed over,
and the reply names what it lacks. A sample asked for by its id is held to the same.

**A rehearsal** is marked in the runner's configuration, `"rehearsal": true`. The stand-ins (`fake`, `standins/`) are
taken on such a runner and nowhere else, a document that says `stand_in` passes nowhere else, and neither kind of runner
is answered with a sample the other kept. Every reply about a rehearsal or about a sample that stand-ins made says so.

A run that was killed could not give its machine back. The provider ends every machine at its own deadline, and
`python3 -m discover.new_sample reap --config <file> --machine <out>/new/machine.json` stops it and looks for it.

**Not connected: admission of a sample from a real machine.** The admission program (`python3 -m discover.admission`) is
not in this tree yet, and this repository holds no provider of real machines. The preflight is
`benchmarks/workload/preflight.py` where the tree has it; the rehearsal does not run it. What is here rehearses the flow
with stand-ins (`standins/`, `fake_machine.py`), and no GPU sample has been taken this way:

```bash
python3 -m discover.demo.new --out /tmp/discover-new            # to the reply
python3 -m discover.demo.new --out /tmp/discover-new-2 --fail timeout
```

`--fail` takes `preflight`, `no-start`, `never-ready`, `timeout`, `job`, `stop`, `unverified`, `admission` or `analysis`.
`steps.md` says of each step whether it ran for real.

## Limits

- Every gain is an upper bound from the sample. None was measured.
- **Sampling from an issue is rehearsed only** (above): off by default, SGLang only, and no run has used a GPU.
- **The agents' confinement has not been independently verified.** Each agent runs with its inputs read-only, one
  directory to write, no network but the model, and no key in its environment (`sandbox.py`, `netns.py`,
  `endpoint.py`). Do not take that for a security boundary: use a runner on which anyone who can write to the repository
  may run code.
- A pack records the paths of its traces and sources. They are copied into what the agents read only where they lie
  below the sample's directory or a source directory given on the command line; anything else stops the run.
- The agents read the text of a sample: its traces and source files. Run only samples you trust.
- A sample that passes the gate can still be unrepresentative: the lists are about that sample and that load only.
- An agent's judgement varies from run to run. The same sample run twice gives much the same conclusions, but the list
  of what is handed out can differ.

## Files

| File | What |
|---|---|
| `local.py`, `simulate.py`, `demo/` | the three ways to run it by hand |
| `intake.py`, `job.py`, `publish.py` | the steps of the workflow |
| `new_sample.py`, `registry.py`, `verdicts.py`, `weights_first.py` | taking a new sample, keeping it, and what it has to show |
| `provider.py`, `fake_machine.py`, `standins/` | the machine a sample is taken on, and what rehearses it |
| `reply.py` | what a run may say outside its runner |
| `run.py`, `review.py`, `review_task.md`, `agents.py` | the analysis, the review and the second round |
| `sandbox.py`, `netns.py`, `watch.py`, `endpoint.py`, `budget.json` | where the agents run and what they may spend |
| `evidence/`, `campaign/check/`, `campaign/rank/` | the evidence pack, the checker and the ranking |

Where a directory is missing, the programs say which and stop.
