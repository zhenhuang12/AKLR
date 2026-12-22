# Optimize and deliver kernels

## Route

Use this playbook for new kernels and reoptimization. The Orchestrator owns the request across
runs. A fixed, fully specified request can enter `kernel-campaign.yml` directly. The current
Worker exercises the orchestration path with simulated outcomes. Tell the requester what will
run if they ask for actual tuning. Never infer a speedup or accuracy claim from a simulation.

For real optimization, pin the comparator, baseline SHA, input Points, image and hardware.
Maximize by default, keeping the best eligible candidate until directions run out. Use Reach
only with an explicit threshold and statistic. Apply it per Point unless the request specifies
an aggregate. A target meets its goal when it
reaches its threshold or, under Maximize, when no direction is left. Escalate conflicting tradeoffs
and changes to the authorized scope.

## The plan

`targets` is a JSON array of 1 to 64 objects `{"id": ..., "ranks": ..., "outcome": ...}`:

- `id`: a lowercase slug matching `[a-z0-9][a-z0-9_-]{0,63}`, unique in the plan.
- `ranks`: an integer from 1 to 8, the GPUs the target uses on one node. Default 1.
- `outcome`: how the test Worker ends the target. Default `success`.
  - `success`: finishes.
  - `failure`: fails on every attempt.
  - `interrupted`: is interrupted on attempt 1 and finishes when the run is re-run.
  - `stopped`: stops on purpose and is never retried.
  - `unmet`: finishes without meeting its goal, in every run.

When targets were given at dispatch, use exactly those. Otherwise take the targets the request
names explicitly and fill in only the defaults it does not state. Never invent a target, a rank
count or an outcome.

## Missing or unclear conditions

When the request does not name its targets, names more than 64, or states anything that does not
fit the plan above, do not dispatch. With an issue, call `add_comment` on the supplied issue number,
listing exactly what is missing or wrong and how to re-run (`/shepherd kernel` or the
`shepherd:kernel` label). Without an issue,
call `noop` with the same explanation.

## Dispatch

When the plan is complete, call `kernel_campaign` once, with no `ref` and with exactly these string
inputs: `request` is the supplied request, unchanged, `issue` is the supplied issue number or an empty string,
`continues` is the Worker run to resume or an empty string, `reason` is one sentence on why you
delegate this plan, `targets` is the plan as compact JSON, `deliver` is `"false"`. Only a maintainer dispatching `kernel-campaign` directly may
authorize delivery. Post no comment after a dispatch: the campaign reports its own progress and
records its conclusion on the issue. A request has one campaign at a time: a second
dispatch is refused unless it continues the latest one after it ended.

## Recovery and delivery

Check the saved plan and the result artifact for each target before deciding what to repeat.
Leave targets that met their goal alone. Continue the others by how they ended:

- `interrupted` or without a result: continue unchanged.
- `failure`: continue only when the evidence shows what to change, or that the failure was not the target's own.
- `stopped`, or finished without meeting its goal: continue only with new information, a changed goal or a strategy the
  evidence has not ruled out. Otherwise ask whether to accept the best result.

The test Worker ends a `failure`, `stopped` or `unmet` target the same way every time, so ask instead. A person can
still rerun the failed jobs with `/shepherd retry <run_id>`. A revised objective or wider scope warrants a
separate request. A completed assignment alone cannot close a request with outstanding targets.

Only a fully successful, explicitly authorized simulation may deliver its report as a draft.
For real work, require independent per-Point evidence on the candidate SHA, report regressions
and gaps, and keep human changes on an existing PR. Ask before a partial delivery outside the
agreed scope.
