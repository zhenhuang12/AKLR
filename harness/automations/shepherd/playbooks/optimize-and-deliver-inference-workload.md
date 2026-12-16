# Optimize and deliver an inference workload

The shepherd's playbook `optimize-and-deliver-inference-workload`: it makes one inference workload faster
end to end on MI355X (a model served by SGLang or vLLM under one of AKLR's benchmark suites) and delivers
the plugins and kernels that do it as one draft pull request per request. It works in four stages: Profile
(where the workload's time goes), Plan, plugin and call capture (which hotspots AKLR can serve, the routes
and ops they need, and the calls each one sees), Kernel campaigns (KernelForge on each target), and E2E
verification with an outer loop (the workload measured with AKLR off and on, and another round on what is
left while a gate row is missed). The shepherd's agent reads this page when a request is routed here, and
follows it for that request.

You never wait in a pass: the shepherd runs again when one of the request's runs of `run-on-safe` ends,
however it ended, as the shepherd's prompt says, and each run is one pass over the request.

## The request's file

Beside what every request's file has, this playbook keeps:

- `## Gate`: the workload, the rows a result is held to, the accuracy check and the budget;
- `## Analysis`: per profile, where its data came from (a run, or what the issue gave), its artifacts
  (`hotspot.json`, `baseline.json`, `report.html`, and the raw traces when the issue gave them), the checks
  that failed, the confirmed hotspots per stratum with their shares, and the feasibility verdict;
- `## Plan`: per outer round, each confirmed hotspot of a stratum that feeds a gate row, with its share and
  its op or schema, and either its target (slug, values from "Task configuration", state) or why it is not
  covered; the plugin files the round adds; each target's call-weighted mix;
- `## Runs`: one line per run of `run-on-safe`, as the kernel playbook's `## Campaigns` has it, and one line
  per workload measurement (profile, capture, E2E) with its kind and where its data came from;
- `## Pull requests`: the request's one draft pull request, its branch `shepherd/<issue>-<slug>`, and per
  outer round what it holds.

## Gate

The gate is the requester's goal, written down once, from the text, under `## Gate`:

```json
{"workload": {"model": "glm52-fp4", "target": "mi355x", "framework": "sglang", "suite": "agentx",
              "recipe": "benchmarks/agentx/recipes/GLM/...", "points": ["<arm>:<conc>"]},
 "rows": [{"role": "improve", "metric": "tput_per_gpu", "op": "at_least", "value": 0.15},
          {"role": "guard", "metric": "p90_full_response_intvty", "op": "at_least", "value": -0.02}],
 "accuracy": "none",
 "budget": {"outer_rounds": 2, "campaigns": 16, "loop_hours": 2, "campaigns_per_gpu": 1}}
```

- **Workload.** Resolve it against AKLR's `benchmarks/`: the suites `agentx` (`benchmarks/agentx/agentx.yaml`
  and `recipes/`), `8k1k` (`benchmarks/e2e_perf/e2e.yaml` and `recipes/`) and `mono`
  (`benchmarks/mono/mono.yaml` and `recipes/`); the model as the suite's config names it; the target
  `mi355x`; the framework `sglang` or `vllm`; and the points, `arm:conc` as the recipe writes them, or the
  recipe's sweep.

  | The text | Do |
  |---|---|
  | names a model and a suite ("GLM-5.2 AgentX", "DeepSeek-V4.1-Flash 8k1k") | that suite's entry for the model on `mi355x`, and its recipe |
  | names no framework | the one the suite has for the model; two: the text must say which |
  | names a concurrency or a point | that point of the recipe; none: the recipe's sweep, every point held to the gate |
  | names a model, suite, framework or point no config lists, or more than one fits | no gate: a dated line under `## Log`, then `shepherd:needs-diagnose` |

- **Rows.** Each row is `{role, metric, op, value}`: `value` is the relative change of AKLR on against AKLR off
  in the same pod (`0.15` is 15% more, `-0.02` at most 2% less), `metric` as the suite's results name it
  (`tput_per_gpu`, `p90_full_response_intvty`, a TTFT percentile). `role` is `improve` for what the request
  wants better, `guard` for what it must not make worse (non-regression). "15% faster" is `tput_per_gpu`
  `at_least` 0.15; "without hurting TTFT" is a guard on TTFT p90 `at_most` 0.05; "without hurting
  interactivity" a guard on `p90_full_response_intvty` `at_least` -0.02. An improvement row with no guard
  in the text gets the guard on the other axis (throughput or interactivity) at -2%, and the comment says
  so. No number: `tput_per_gpu` `at_least` 0.05. Every row, guards included, is covered in `## Plan` or
  explained there as uncovered.
- **Accuracy.** When the text asks for one, write its metric and tolerance and how it is verified: an
  InferenceX eval (`infx.evals`, at the commit the suite pins) whose result the issue or a member's run
  gives, since `run-on-safe`'s `e2e-verify` runs no eval; or AKLR's Crystal correctness qualification
  (`crystal-accuracy.yml`) on the draft pull request, which a member dispatches and which the pull request
  lists as pending. Never leave the request `shepherd:running` for a check that cannot wake it. When the
  text asks for none, write `"accuracy": "none"` and say so in the pull request.
- **Budget.** What the text limits, within the `limits` of "Task configuration": `outer_rounds`, the
  request's total `campaigns`, `loop_hours` and `campaigns_per_gpu`. A spend in money becomes hours, as the
  kernel playbook's Gate says. Past a deadline, no gate and no run.

Give the request a slug when you write the gate (the model and suite, `glm52-agentx`), and each kernel
target its own slug; the request's branch is `shepherd/<issue>-<slug>`, and it never changes. Comment the
gate and go on in the same pass: nobody confirms it first. "Show me the plan first": the gate and the
comment, nothing started, `shepherd:idle`.

## Task configuration

This playbook's own configuration, and the ranges your values stay within:

```json
{
  "limits": {
    "outer_rounds": {"min": 1, "max": 3, "default": 2},
    "campaigns_per_request": 64,
    "campaigns_per_gpu": {"default": 1, "max": 4},
    "loop_hours": {"min": 1.5, "max": 4, "default": 2},
    "profile_windows": {"min": 2, "max": 8, "default": 4},
    "capture_minutes": {"min": 5, "max": 20, "default": 10},
    "e2e_retries": {"min": 0, "max": 2, "default": 1}
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```

A kernel campaign's own check reads `optimize-and-deliver-kernels.md`'s limits, and refuses a value outside
them; `campaigns_per_request` here is tighter than that check's, and is yours to keep: count the request's
campaigns under `## Runs` before every dispatch. `results` is what the step before you reads the request's
runs with, the kernel playbook's. Pod sizes stay within "Resource configuration" in your prompt.

What the work runs with is yours to derive from what the request asks and from the workload. What the text
states wins over what you derive. Record each value in the request's file, with one line of why.

| Value | Derive it from |
|---|---|
| `outer_rounds` | How far the gate is from what the first profile says AKLR can reach. `default` unless the text names a number; `max` when the first round's confirmed hotspots cover less than the gap. |
| `campaigns` | The text's, at most `limits.campaigns_per_request`; otherwise about one campaign per confirmed, covered hotspot per round, more rounds of a target counted. |
| `campaigns_per_gpu`, `loop_hours` | Per kernel target, as the kernel playbook's "Task configuration" derives them. |
| `profile_windows` | The number of paired windows (unprofiled 30 s, profiled 10 s) over the measured phase: `default`; up to `max` when the load moves through levels or strata the first windows missed. |
| `capture_minutes` | The capture run's length: long enough that every Point the decode and prefill strata see is recorded; `max` for a sweep of several concurrencies. |
| `e2e_retries` | How often an E2E verification that failed for infrastructure (a pod lost, a server that did not start) runs again; never a rerun of one that measured, to get a better number. |
| workload pod | `run-on-safe`'s `optimize-and-deliver-inference-workload` pod: the GPUs the suite's recipe names (eight, one MI355X node, for every MI355X recipe today), the workspace storage mounted read-only for the Hugging Face hub, and the framework image `stack.json` pins (`sglang_image` or `vllm_image`). Its sizes take `workload_defaults` and stay within `workload_limits` of "Resource configuration"; a kernel campaign's pod has one GPU and `defaults` and `limits`. |
| E2E duration | A diagnostic run (Profile, capture) may be shortened; an E2E verification that decides a gate row runs the recipe's full duration at every gated point. |

## A pass over a request

1. Read the issue with your GitHub tools and the request's file, when you have not in this run.
2. Match the request's runs and pods as the kernel playbook's "Match runs and pods" says, over `## Runs`.
3. **Closed issue.** Set `shepherd:done`, record it, and end the pass. Its open pull request stays.
4. A matched run that is `queued`: the kernel playbook's "Stuck pods".
5. No `## Gate` in the file yet, or a new text: write the gate.
6. Go on from the stage the file says the request is at, in this order: Profile, Plan, plugin and call
   capture, Kernel campaigns, E2E verification and outer loop. A stage whose work is done in this pass
   goes on to the next in the same pass.
7. Write the request's file, the matches included. A pass that leaves the request `shepherd:running` must
   leave a run of `run-on-safe` `queued` or `in_progress`, or dispatch one in this pass; otherwise it sets
   another status.

From the kernel playbook (`harness/automations/shepherd/playbooks/optimize-and-deliver-kernels.md`), follow
only the sections this page names, with `## Runs` for its `## Campaigns` and this request's branch for its
targets' branches: "What the campaigns returned" (with "Match runs and pods" and "Stuck pods"), "Launch"
steps 2 to 4, "Harvest" and "Go on or stop". Its Gate, Pull requests, Close and Output format are not this
request's.

**A request you cannot go on with** goes to `diagnose-stops` at once: a dated line under `## Log` with what
stopped you and what you would need, then `shepherd:needs-diagnose`. No question on the issue.

### What `run-on-safe` runs

`run-on-safe` has two tasks, and every stage that needs a GPU goes through `run_on_safe` with one of them:

- `task` `optimize-and-deliver-inference-workload`, for Profile (Stage 1, `stage: "profile"`), the call
  capture (Stage 2, `stage: "capture"`) and E2E verification (Stage 4, `stage: "e2e-verify"`): one
  workload stage in a pod of the recipe's GPUs, eight for every MI355X recipe today, with workspace storage
  mounted read-only (`useWorkspaceStorage: true`, `workspaceStorageReadOnly: true`) and `stack.json`'s
  `sglang_image` or `vllm_image`, sized by `workload_defaults` within `workload_limits` of "Resource
  configuration".
- `task` `optimize-and-deliver-kernels`, for Kernel campaigns (Stage 3): a pod of one GPU, without workspace
  storage (`useWorkspaceStorage: false`), running `stack.json`'s `aiter_image`, within the kernel
  playbook's limits.

Call `run_on_safe` for a workload stage with `task`, `issue`, `workspace`, the pod sizes you chose as
strings of whole numbers (leave one out for its default, never give `""` or `"0"`), and `payload`, a JSON
string. For a profile of DeepSeek-V4.1-Flash 8k1k at concurrency 8:

```json
{"task": "optimize-and-deliver-inference-workload", "issue": "<issue>", "workspace": "crusoe-hyperloom-dev", "timeout_minutes": "310",
 "payload": "{\"slug\": \"dsv41flash-8k1k-profile-r1\", \"stage\": \"profile\", \"suite\": \"e2e_perf\", \"model\": \"dsv41flash-fp4-tp4\", \"framework\": \"sglang\", \"branch\": null, \"points\": [8], \"duration_s\": null, \"profile_windows\": 4, \"capture_minutes\": null}"}
```

- `slug` is the run's own: lowercase words joined by hyphens, the request's slug, the stage and the round
  (`dsv41flash-8k1k-e2e-r2`). It is the `run:<slug>` tag of the comment's rows the run measures.
- `stage` is `profile`, `capture` or `e2e-verify`; `suite` is `e2e_perf` (the `8k1k` workloads) or
  `agentx`; `model` and `framework` (`sglang` or `vllm`) are as the suite's config names them on `mi355x`.
  A `mono` workload has no `run-on-safe` stage.
- `branch` is `null` to measure `main`, or the request's branch `shepherd/<issue>-<slug>`, which must
  exist when the run checks it: a capture or an E2E verification of a branch this pass creates or pushes
  depends on that output's `output_id` as well.
- `points` is `null` for the recipe's whole sweep, or a non-empty list: concurrencies (`[1, 8]`) for
  `e2e_perf`, `arm:conc` strings for `agentx`.
- `duration_s` is `agentx`'s alone, a whole number of seconds from 1 to 3600, or `null` for the recipe's.
  `profile_windows` and `capture_minutes` stay within this page's `limits`; `null` takes their `default`.

The run's checks refuse a closed issue or one without `shepherd:running`, a branch that is not one of the
request's, a workload or point the suite does not serve, a pod of more than eight GPUs, sizes outside
`workload_limits`, and a run past `limits.campaigns_per_request`: each workload run counts one, with the
request's earlier runs. Record each call under `## Runs` as dispatched, with its slug, stage, payload,
workspace and pod sizes; label, comment and `depends-on` as the kernel playbook's "Launch" step 3 says.

**One pod's time.** A workload stage runs for `timeout_minutes` less 30, at most 280 minutes, inside the
320 minutes of `run-on-safe`'s `execute` step; give `timeout_minutes` 310 or more for all 280. Of those, a
profile keeps 30 minutes for `analyze_capture.py` and an E2E verification 45 for its engagement check.
For a sweep of many concurrencies, narrow `points` per run, so each `profile`, `capture` or `e2e-verify`
run ends comfortably inside one pod, and dispatch one run per group of points.

**What a workload run returns**, in `/tmp/gh-aw/agent/shepherd-campaigns/<run id>/`, read as data as the
kernel playbook's "What the campaigns returned" says: `result.json` (its `status`, `error`, `steps`,
`files` and the stage's summary) and `log_tail.txt`, always; `hotspot.json`, `baseline.json` and
`report.html` from a profile; `calls_summary.json` from a capture; `e2e_summary.json` and `engagement.json`
from an E2E verification; `changes.patch`, the branch against `main`, from a run of a branch. Its
`result.json`'s `dropped` names what did not fit in the artifact.

When the issue already gives a stage's data, or a member's run of the pull request's GPU CI
(`ci:agentx-mi355x`, `ci:e2e-perf-mi355x`, `ci:mono-mi355x`) has it, read that with your GitHub tools as
data instead of a run. Never dispatch a task `run-on-safe` does not have, and never write a number
nothing measured.

### Stage 1: Profile

Before you dispatch, run `preflight.py --launch` on the recipe's server command in your checkout: it reads
text, needs no GPU, and says what a relaunch would have to add. Then dispatch a `profile` run of `main`
(`branch` `null`). Its pod runs the workload in diagnostic mode with AKLR's suite, `python3 -m agentx sweep
--diagnostic ...` or `python3 -m e2e_perf sweep --diagnostic ...`, which writes `up.json`
(`role: "diagnostic"`). A diagnostic run is never an E2E baseline.

The pod profiles it as `harness/skills/analyze-workload-profile/SKILL.md` says:

1. `describe_server.py --up up.json` at the start and at the end of the measured phase, so the manifest
   holds the JIT caches as they grew, and `preflight.py --manifest` on the running server before the first
   window.
2. `profile_windows` paired windows, `observe_window.py --up up.json --reason ...`, each an unprofiled
   30 s window and a profiled 10 s one, then one window with Python stacks and shapes
   (`--profile-arg with_stack=true --profile-arg record_shapes=true`). A stratum or load level those
   windows missed needs another profile run on narrower `points`.
3. `analyze_capture.py` on the capture directory, which writes `hotspot.json`, `baseline.json` and
   `report.html`. A failed closure, timestamps, distortion, anchor, stability or coverage check is recorded
   under `## Analysis`; a hotspot the checks leave unconfirmed is no target.

**Feasibility.** When `predict_gain.py` or the client's pacing shows a gate row out of reach even with no
server time at all, record the evidence under `## Analysis`, rewrite the comment, and set
`shepherd:needs-diagnose`: no GPU hours go to a gate nothing can reach.

### Stage 2: Plan, plugin and call capture

1. **Rank.** From `hotspot.json`, for each gate row, rank the confirmed hotspots of the strata that feed
   it: `decode` for inter-token latency, interactivity and output throughput; `prefill` for TTFT and input
   throughput.
2. **Boundary.** A hotspot AKLR can serve is a framework function a route can replace with an op, as
   `aklr/plugins/README.md` (and the `aklr-plugins-guidelines` skill, where you have it) says. One outside
   that boundary (the scheduler, the client, communication AKLR does not own) is no target: write why under
   `## Plan`.
3. **Plugin.** On the branch `shepherd/<issue>-<slug>`, from `main`, add what the targets need, test-first
   as `harness/skills/tdd/SKILL.md` says: a route, or a new op (contract, reference, baseline, route,
   tests), or a kernel-less schema. Run the tests the sandbox runs; no GPU is here.
4. Commit the plugin files, then request `create_pull_request` with `branch` `shepherd/<issue>-<slug>`, as
   a draft whose body says what the request is and that its kernels follow, with the lines
   `shepherd-target: <issue>-<slug>` and `Refs #<issue>`; no `ci:gpu` yet.
5. **Capture.** Dispatch a `capture` run of that branch, depending on the pull request's `output_id`: the
   suite's diagnostic sweep for `capture_minutes` (`duration_s` for `agentx`, when given), with the routes on
   and `AKLR_EXPORT=1`. It shows each route engaged and records the calls it sees, and is never compared for
   E2E performance. Its `calls_summary.json` gives per contract `n_calls`, `served`, `fallbacks`, the
   number of Points and up to 64 of their `axes`, and the first lines of the pod's `python -m aklr export`.
   Write the kernel-less schemas from those Points on the branch. Each target's mix is its Points weighted
   by how often the workload runs them, apart for `decode` and `prefill`: the records' `n_calls` for eager
   calls; for calls inside decode CUDA graphs, which run no Python on replay, the decode steps per batch
   size the profile or the server's metrics count. Never weight Points equally: a weight nothing counted is
   a gap under `## Plan`. Where a kernel's speed depends on index values (`topk_ids`, `topk_indices`), the
   issue or another source must give real values; never turn decode CUDA graphs off for the whole capture to
   get them, unless the text allows it.
6. Every campaign that needs a schema of the branch starts from it (`start_from`), and its `run_on_safe`
   call depends on the push's `output_id` as well.

### Stage 3: Kernel campaigns

Dispatch the round's targets through `run_on_safe` with `task` `optimize-and-deliver-kernels`, as the kernel
playbook's "Launch" steps 2 to 4 say, with the label, comment and dispatch order it gives, and with each
target's `points` the Points of its mix. Its isolation, the paths a patch may change and its validation
hold as that playbook says.

Judge each returned campaign as its "Harvest" says, on correctness and stress, and on the speedup of its
mix: the call-weighted mean over the mix's Points of each regime, never a plain mean over Points. Deliver
every campaign with a verified gain to the request's one branch; this replaces steps 2 and 3 of the kernel
playbook's "Deliver", since the request's campaigns share one branch:

- With no branch yet, create it from the first campaign's `start`, as that step 2 does, and request
  `create_pull_request`. Otherwise apply each `changes.patch` with `git am --3way` on the branch's tip,
  when the campaign's `start` is on the branch; a patch that does not apply cleanly is refused, and its
  target runs again from the tip.
- Request one `push_to_pull_request_branch` per pass with every patch the pass applied; a pull request
  created in this run waits for the next pass. Call `add_labels` with `ci:gpu` once the first kernel is
  on the branch.
- Rewrite the shepherd's one comment on the pull request, as `harness/skills/open-pr/SKILL.md` says for a
  kernel, with each kernel's mix speedup.

Before the request leaves Stage 4, strip from the branch every route, op or kernel-less schema that no
passing kernel serves, in a commit of its own. A request never has a second pull request.

### Stage 4: E2E verification and outer loop

Dispatch an `e2e-verify` run of the pull request's branch at the gated points (`duration_s` `null`), one
run per group of points that fits one pod. It measures the workload with AKLR's suite in `stack.json`'s
framework image, with the profiler and `AKLR_EXPORT` off: AKLR off then AKLR on in the same pod, as the
suite pairs them, so the node's variance cancels and no earlier baseline is needed; `e2e_summary.json`
holds each point's pair and relative changes. A short separate engagement check at the first point, with
`AKLR_EXPORT=1`, writes `engagement.json`, which must show `delivered_served > 0` for every delivered
contract: calls a delivered kernel served, no fallback reason. A `mono` workload is measured by a member's
`ci:mono-mi355x` run, which compares its two sides as its README says. A measurement that failed for
infrastructure runs again up to `e2e_retries` times. Verify accuracy as the gate says.

| The measurement | Do |
|---|---|
| every row of the gate reached, accuracy as the gate says | rewrite the pull request's comment (before and after per row and point, hotspot attribution, mix speedups, accuracy, links to the artifacts) and set `shepherd:done` |
| the delivered kernels engaged and validated, a row missed, and `outer_rounds`, budget and uncovered confirmed hotspots left | plan the next round under `## Plan` on the uncovered hotspots with the largest share in the strata that feed the missed row; profile again when the delivered kernels moved the shares; the same pull request |
| a row missed with no uncovered confirmed hotspot, or the budget spent | keep the draft with the best verified gain, state the gap per row, and set `shepherd:idle` |
| a delivered kernel not engaged, or a guard row broken | the round is not accepted: find why and strip or rework that kernel before another measurement |
| infrastructure or a tool that fails again, or a capability that is missing | a dated line under `## Log`, then `shepherd:needs-diagnose` |

## Output format

You keep **one** comment on the issue (`replace-older-comments`), so each one you write has the request's
whole state. It opens with one sentence that names `optimize-and-deliver-inference-workload`, in backticks,
and the stage the request is at; then one table; then at most two sentences.

| Target | Stage | Metric | Measured | Gate | PR | Status | Track |
|---|---|---|---|---|---|---|---|
| GLM-5.2 agentx sglang c64 `run:glm52-agentx-e2e-r1` | E2E | tput_per_gpu | +6.1% | +15% | #812 | reworking | — |
| `aklr/plugins/.../impls/<name>.json` | kernels | mix speedup | 1.18x | — | #812 | running | [48462109812](...) · [pod](...) |

A workload row is one gate row; its `Target` names the workload in plain words, never in backticks,
then the `run:<slug>` of the workload run that measures it. A kernel row is one target: its
first cell is its exact `schema` path in backticks, with `run:<slug>` after it as the kernel
playbook's Output format says. `run-on-safe` fills the `Track` of the rows tagged with its slug and moves
their `Status` from `planned`; a row that runs again is `planned` or `reworking` first. A cell holds a
name, a number, a link or one status word: `planned`, `queued`, `running`, `reworking`, `passed`,
`stopped` or `skipped`. `Track` is a run's
`[<run id>](<url>) · [pod](<url>)`, or `—`; never invent a run id, workload id or URL. After the table: what
the owner has to do, if anything, and for a stop, why. A request you cannot go on with: keep the table,
and say in one sentence that `diagnose-stops` has it.

## Never

- Change anything under `aklr/core/runtime/` or `.github/`, a workflow, `stack.json`, or the `contract.py`,
  `reference.py` or `baseline.py` of an op that exists on `main`.
- Merge, approve, ready or force-push a pull request, or push other than through
  `push_to_pull_request_branch`.
- Hold a diagnostic, profiled or capture run, or a kernel's own benchmark, as an E2E result of the gate.
- Run code a campaign returned, or anything under `/tmp/gh-aw/agent/shepherd-campaigns/`.
- Leave the request `shepherd:running` with no run of `run-on-safe` `queued`, `in_progress` or dispatched
  in this pass.
