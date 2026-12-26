# Optimize a served model end to end

## Route

Use this playbook to raise a metric of a workload that the benchmarks define. The request goes in rounds until the goal is
reached and accepted, or no direction is left. Every round starts from the version the last one left.

What was decided stays with the request:

- The branch `shepherd/inference-<request>` holds the accumulated version. Only programs commit to it, one commit for each
  round. It starts at the commit of the first round and does not follow `main`.
- `evidence/<run>/results/e2e.json` of an `inference_campaign` run has the round: what was kept or dropped and why, `gain`,
  `total_gain`, `noise` and `next`. `results/diagnosis/` beside it has `hotspots.json` and `diagnosis.md`.
- Your ledger entry has why you chose what follows. Name the hotspots, the estimate and what the last round measured.

There is no limit on rounds, GPU time or cost.

## What the request must say

- **The workload**: model, engine, hardware, input and output lengths, and concurrency. Find its id
  `<model>/<target>/<framework>/<workload>` in `benchmarks/e2e_perf/e2e.yaml`. A workload that is not there has to be added
  first: ask.
- **The goal**: the metric, and the gain to reach if the request states one. The other two of total throughput, P90 TTFT
  and P90 TPOT must not get worse beyond the noise. Ask when the request accepts a trade between them.
- **What may be changed.** Kernels and AKLR interfaces always. A serving argument or an environment variable only when the
  request names it with its values. The engine's and AITER's source, never: report the place and the expected gain. The
  model, precision, load and concurrency are fixed.

Final acceptance needs the model in `benchmarks/accuracy/accuracy.yaml`. When it is missing, say so with `add_comment` in
your first answer and go on: it has to be there before the final acceptance, on the request's branch too.

Ask with `add_comment` when something is missing or unclear, and do not dispatch.

## The end-to-end step

`inference_campaign` takes one target. All of them have the id `e2e`, so that only one runs at a time.

- `id`: `e2e`.
- `workload`, `concurrency`: as above.
- `metric`: `total_token_throughput` (default), `p90_ttft_ms` or `p90_tpot_ms`.
- `goal`: the gain over the original baseline as a fraction, `0.1` for 10%. A lower latency is a gain. Omit it when the
  request states none.
- `mode`: `round` (default) or `acceptance`.
- `granted`: what the request allows to change, `{"arguments": {"mem-fraction-static": ["0.88", "0.9"]}, "env": {}}`, in the
  request's own names and values.
- `settings`: the granted settings to test in this round, each for one cause of the diagnosis:
  `[{"arguments": {"mem-fraction-static": "0.9"}}]`.
- `simulate`: only when the request asks for a simulation. See the end.

A round takes the kernels of every ended kernel run of the request that no round has tested. Do not name them.

## The rounds

Every dispatch but the final acceptance is a step: set `step` to `"true"`.

1. **Complete the baseline.** AKLR serves no kernel without measurements. List the kernels the model can use that lack them,
   those of the model's and the engine's directories and the shared ones its layers call:

   ```bash
   git ls-files 'aklr/plugins/**/impls/**/*.json' | while read -r file; do
     jq -e '(.kernel.sources != []) and all(.workloads[]; has("speedup") | not)' "$file" > /dev/null && echo "$file"
   done
   ```

   When there are any, dispatch `kernel_campaign` with one target `{"id": "baseline", "measure": [...], "ranks": 8}`,
   without `branch` because it does not exist yet, and wait for it.
2. **First round.** Dispatch `inference_campaign`. It measures the baseline and its noise, and diagnoses it. The baseline
   has every kernel of `main` that qualifies: the run fails with `kernels without measurements` when the workload calls one
   that has none. Then have `kernel_campaign` measure the files of those ops, and dispatch the round again. A kernel
   that its results say `differs from the measured kernel` was changed on `main` meanwhile: AKLR does not serve it in the
   baseline. Name it in your report.

   It also adds a schema without a kernel for every Point that the workload calls and no file has. `schemas` in its results
   gives each path with its Points. The files are only on the request's branch, not in your checkout. With an `export_failure` there are none: name it in your report, and
   work only on hotspots that need none of them.
3. **Look up every hotspot.** The diagnosis does not know AKLR. For each hotspot with `confidence` `confirmed` and a
   `max_gain` above the noise, find out whether AKLR has an interface for its call site, shapes and dtypes: step 1 of
   `harness/skills/add-aklr-plugin/SKILL.md` says how, without its run of the workload. Start from what the stacks settle:

   ```bash
   python3 harness/automations/shepherd/scripts/inference/opportunities.py report <hotspots.json> --checkout .
   ```

   Your checkout is `main`: a stack whose lines do not fit it reads as `not shown`.
   `harness/skills/find-aklr-opportunities/SKILL.md` says how to settle the rest. Sizes that agree do not make a kernel fit:
   the attrs, dtypes and layout of the Point have to agree too. A `hypothesis` starts no work, because its
   time may not be there. `why` is a lead for the kernel's author, and may be open.
   Where there is an interface, look for the Points of the hotspot in the op's files under `impls/` and in `schemas` of the
   first round.
4. **Dispatch all of them at once**, in one answer, one run for each hotspot, but for the plugin steps that have to follow
   one another, as below. Go by `max_gain`, the largest first: it is the share of the time and the distance to the
   hardware's limit in one number, and the runs get their GPUs in that order.
   - **A file with a kernel has its Points**: `kernel_campaign` with that file as `schema`.
   - **Only a schema without a kernel has them**: `kernel_campaign` with the path of that schema and
     - `points`: of its Points only those that the shapes in the diagnosis show the measured load to use, copied exactly. The
       export has every batch size that the engine captured.
     - `starting_kernel`, where the kernel playbook asks for one: usually the file of the op's existing kernel for another
       size, with that kernel's language as `backend`.
   - **AKLR has no interface**: `plugin_campaign`, as below. As soon as it met its goal, dispatch `kernel_campaign` for the
     schemas that its report names, which are of the second case. Do not wait for a round to measure the interface: both go on
     at the same time.

   The targets of `kernel_campaign` are defined in `harness/automations/shepherd/playbooks/optimize-and-deliver-kernels.md`,
   section "The plan". Give `branch` as `shepherd/inference-<request>`. A schema that is split by its Points goes out as one
   target for each regime, each in a run of its own. The hotspot with the largest `max_gain` may have several runs, in
   different backends.

   Give every `kernel_campaign` the input `then`, a string with the next end-to-end step in JSON, its target as above:
   `{"workflow":"inference-campaign","targets":[{"id":"e2e",...}]}`.
5. **Test end to end once, when all kernels are done.** A round takes long, and it tests all new kernels together. A program
   starts the step in `then` when the last kernel run has met its goal and no other run is working or waits for you. Never dispatch a round while a kernel or plugin run is working, or while one is still to be continued
   or dispatched, however large its expected gain is.

   You are woken for a kernel run that did not meet its goal and for every plugin run. Continue or dispatch what follows, with
   the same `then`. Whichever run you were woken for, when nothing is left to dispatch and no run is working, dispatch the
   round yourself if a kernel or an interface is untested: the program starts none after a run that woke you.
6. **After a round** do what its `next` says, with new hotspots from 3 on. A round that changed nothing has no new diagnosis:
   the last one holds. Write in your ledger entry what the kernels should have given and what the round measured. The command
   takes the slowest speedup of each kernel, by its hotspot, over the served kernel, or over the baseline where AKLR served
   none:

   ```bash
   python3 harness/automations/shepherd/scripts/inference/hotspots.py estimate \
     --evidence /tmp/gh-aw/agent/evidence <hotspot id>=<speedup> ...
   ```

   When a kernel covers only some of a hotspot's calls, its share is only theirs: say so instead of using the whole.

Tell the user with `add_comment`, once, when the `max_gain` of all remaining hotspots together cannot reach the goal, and go
on with those worth doing.

A `max_gain` that needs a change nobody granted: say with `add_comment` what it is, the evidence, the gain and the permission
it needs. Go on with the rest.

## The plugin step

`plugin_campaign` takes one target: `id` (`plugin-<hotspot id>`), `workload`, `concurrency`, `hotspot` (the hotspot's object
from `hotspots.json`, unchanged), `findings` (what earlier tries showed, a text) and `language` (`flydsl` by default, `triton` or `hip`). It commits the interface with its
schemas only when the workload calls it and AKLR's validation can run its baseline. When it did not, never start kernel work
on it. A baseline that cannot run is named in `reason` of the results: pass it on in `findings`. Read `results/calls.json` of the run,
the calls that AKLR's routes and ops saw and how each ended, and try once more with `findings`: one that is absent there was
never called, so the interface has to attach to another function of the hotspot's `stack`, and `out_of_contract` or another
reason says what declined it. Where the hotspot has no `stack`, an earlier diagnosis wrote it: say in `findings` that the
functions on the way are not known from the trace.

Plugin steps that would change the same op run one after another, because the second to commit would conflict. They are those
of hotspots whose calls go through the same function or class of the engine, as `call_site` shows, or that would extend the
same op of AKLR: the all-reduces of prefill and decode both belong to `GroupCoordinator.all_reduce`. Dispatch the one with
the largest `max_gain` first, and the next when it has ended, so that it extends what the first committed. Name those that
wait in your ledger entry. All others run at the same time.

A plugin run that failed although its result met the goal could not commit: its change conflicts with another one on the
branch. Dispatch the plugin step again, which starts from the newest version. `/shepherd retry` would conflict again.

The next round first measures the interfaces that were added since the last one, without new kernels. Where they alone make
the version worse, the round takes all of them off the branch and drops their kernels: the row `new interfaces` of its
results says by how much. An interface has to be free until a kernel is served, so the route does too much before it
decides. Dispatch the plugin step again with the measured cost in `reason`, one interface at a time when there were
several. Only for an interface that a round has dropped, start kernel work after a round kept its new version. Do not wait
for kernel runs of the dropped interface. After a second drop leave the hotspot and report it.

## The end

Go to final acceptance when a round's `next` says so, or when every remaining `max_gain` is below the noise or outside of what
is allowed. Wait first for the runs that are working.

Dispatch `inference_campaign` with `mode` `acceptance` and without `step`. It measures the original baseline and the
accumulated version at every concurrency, repeats the goal's, and runs the accuracy benchmark. It completes the request when,
at the goal's concurrency, the goal is reached and no other metric is worse, and the accuracy passes. Other concurrencies do
not decide: `next` names those that are worse. Pass them on to the user.

When it did not:

- only the gain is too small, and directions are left: go on with a round, also without new kernels. It starts from the gain
  that the acceptance measured and profiles the version again.
- another metric is worse or the accuracy did not pass: say so with `add_comment` and ask. No round finds the cause.
- no direction was left: finish. Report with `add_comment` the gain of the best version, the gap to the goal, what limits
  the workload now and which permission would help.

When no round kept anything, skip the acceptance and report the diagnosis.

## Recovery

- A failed end-to-end step decided nothing. Dispatch it again when its reason is not the request's own.
- `next` says that the trace is not complete, after two captures: report what is confirmed, start no kernel work and ask.
- A round in which AKLR served none of the new kernels measured nothing, and is no round without improvement. Its reasons
  say which kernels. Find out why before you dispatch more for the same hotspot.
- A failed `diagnose` job is repeated by `/shepherd retry <run>`. A diagnosis that `finish` found invalid is not: dispatch a
  round without new kernels, which profiles again.
- The accuracy of a version with kept settings is `unknown`, because the accuracy benchmark cannot test settings. Report the
  measured gain and ask how to go on. Do not dispatch the acceptance again.

## Simulation

Only when the request asks for it. Nothing uses a GPU, and no number says anything about AKLR. `simulate` of an end-to-end
step is an object with the gain of each made-up kernel of the round, `null` for one that AKLR does not serve:
`{"a": 0.06, "b": -0.05}`. It is `{}` for the first round and the acceptance. Use the numbers of the request, skip steps 1, 3, 4
and 5, and let `next` decide. `simulate` of a plugin step is `success` or `unmet`.
