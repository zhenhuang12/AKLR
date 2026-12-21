# Optimize and deliver kernels

Each target gets one campaign: one run of `kernel-campaign` on its own 8-GPU node of the runner
`aklr-gpu-mi355x`, at most 200 minutes, from a fresh start. KernelForge chooses techniques and when
directions run out. Shepherd schedules work, judges the user's goal and delivers the best eligible result.

## Route

For plan-only requests give a short plan and set `shepherd:idle`. Wait for open runs before
rerouting. For new work write `/tmp/gh-aw/cache-memory/request.json` following this example.

```json
{
  "issue": 123,
  "baseline_sha": "<git rev-parse HEAD>",
  "started": "2026-12-17T00:00:00Z",
  "goal": "Reach 1.05x geometric mean speedup per kernel over the original at 5 and 10 tokens",
  "targets": [
    {"slug":"blocks1","schema":"aklr/example/impls/flydsl/blocks1/kernel.json","points":[{"n_tokens":5},{"n_tokens":10}],"mode":"reoptimize","backend":"flydsl","gpus":8}
  ]
}
```

- Record the UTC start and full baseline SHA. Resolve every schema there, its backend and op
  benchmark ranks. Empty `kernel.sources` means `new`, otherwise `reoptimize`. Explain exclusions
  such as kernel-less non-GEMMs that forge_task cannot seed.
- Use one campaign per schema unless separate regimes are requested or independently deliverable.
  Use unique stable slugs (lowercase letters, digits and hyphens). Copy scored `workloads[].axes`
  into `points` or use null for all. Exclude correctness-only Points from scoring. Pin the requested
  comparator, defaulting to the original implementation or the pinned AITER provider for new work.
- **Maximize** by default. **Reach** applies to each scored Point unless an aggregate was requested.
  Preserve explicit statistics. Default “5% faster on average” to ≥1.05× geometric mean per kernel.
  Set `repeat_benchmark: true` on reoptimization targets requiring threshold confirmation or
  an explicit repeat. Near ties are always rechecked. End-to-end claims need matched benchmarks.
- Add only explicit limits at request level. `deadline` includes queuing (UTC like started).
  `max_rounds` caps the native rounds of each campaign, `loop_hours` bounds its loop. A GPU budget,
  money or more campaigns per target cannot be set: say so instead of recording one. Put roofline
  targets in the goal and require measured evidence.
- Save the request, comparisons, plan and decisions in the issue's working notes. Set
  `shepherd:running` with `depends-on` referencing the first dashboard's `output_id`.

## Continue

Read `/tmp/gh-aw/agent/shepherd-campaigns/{progress,index}.json`, the accepted request, returned
evidence and PRs. Keep incomplete history pending. Escalate an unrecoverable request via
`shepherd:needs-diagnose` after independent work drains.

- **Validation passed** requires matching issue, target, base, head and axes, accuracy and stress
  on all Points, finite positive scored timings and no validation problems.
- **Goal met** requires one passing candidate's `validation.scored` against the requested comparator
  and statistic (min/mean/geomean). Use `original_ms → delivered_ms` for the original, or matched
  `versus`, `opponent_ms → candidate_ms` and `direct_speedup` in `points` (`provider_points` for a
  separate provider test). Score a repeat as one pass and report disagreement with `first`.
- **Delivery eligible** requires stage validated, AKLR acceptance, allowed changes and no regression
  on any reoptimized Point. Report a passing mean and regressing Points separately. An eligible
  draft below Reach must state the gap.

Judge Reach even after native `gate_met` or `roofline_target_met`. A target whose campaign ended is in
`finished_slugs` and gets no second campaign; one whose loop crashed is in `blocked_slugs`. Append
finished slugs to `retired`, including targets awaiting delivery. On closure harvest without dispatch.

## Launch

Dispatch every `launchable` target each pass, untried first: the runner's controller queues what
does not fit yet. A target whose run ended before its loop started is launchable again; launch it
once more only after the cause is understood.

Send one `kernel_campaign` per target with task `optimize-and-deliver-kernels`, issue, request_run_id
and JSON-string payload `{"targets":["blocks1"]}`. Use the default model unless otherwise requested.

## Deliver after search

Find PRs in every state by head `shepherd/<issue>-<slug>` or marker `shepherd-target: <issue>-<slug>`.
Honor closed and merged PRs. Open at most one kernel draft per target. At capacity retain eligible
patches and stay running. Never rerun a kernel for a PR slot or artifact.

Use `git mailsplit` on the best eligible changes.patch. Review each message. From the result's
start, apply kernel-only messages confined to aklr/ and tests/ with `git am --3way`. Reject
aklr/core/runtime/, mixed or unexpected paths. Check the final branch diff. Wait for all regimes
of one schema. Prefer one validated candidate covering them. Combine compatible changes in one
draft with all markers, pending ci:gpu and matched measurements on the exact combined head across
the full schema. Report conflicts and missing evidence.

Follow harness/skills/open-pr/SKILL.md. Include Refs #<issue>, the plain-text marker,
validation.base, comparator, Point results, goal and gap. Use `feat(<language>): <schema name> kernel`
and ci:gpu for code. Combine verified reusable lessons from standalone
harness/skills/kernel-optimization-book/ messages in a separate draft. Report absent deliverables.
Leave CI to PR maintenance. When runs and deliveries drain, set `shepherd:done` or `shepherd:idle`
for closure or limits cutting search short. Explain the stop or Reach gap.

## Dashboard

On first publication or material change, use `add_comment` with the issue's `item_number` and
English `body`. Omit `comment_id`: gh-aw replaces the existing `aklr-shepherd[bot]` dashboard.
Never make `add_comment` depend on `kernel_campaign` or `dispatch_workflow`. Confirm dispatch from Actions
on the next wake and refresh links. Lead with **Kernel Optimization**,
status, workload, platform, **Goal** against the pinned baseline and any explicit limits remaining.

In **Highlights**, explain gains and regressions. Count goals met, eligible targets and distinct
PRs separately. Count each target once as Pending, Assigned (queued or running), Completed (eligible
Reach or normal Maximize finish), Stopped (early end or shortfall) or Blocked (needs recovery).
Keep search status while delivery waits.

Keep **Campaigns** expanded with `Kernel | Status | Speedup | PR`. List every target in request
order from the first plan. Link each short name, distinguished by specialization and Points, to
`https://github.com/<owner>/<repo>/blob/<request.baseline_sha>/<target.schema>` using the full SHA.
Show status and best validated speedup as plain text. Link PRs by number, flag deferred or
withheld delivery and use — for missing values. For same-pass drafts give each `create_pull_request`
a unique `temporary_id` and `output_id`. Use plain `Draft #aw_pr1` for temporary ID `aw_pr1` in
`add_comment` with `depends-on` referencing those output IDs. Use separate `<details>` for these tables.

- **Benchmark results** — show paired baseline → candidate latency with units and speedup per
  Point. Link the evidence and separate **Best validated** from **Delivered** when they differ.
- **GPU runs** — `Kernel | Run | Status`, one row per run of `kernel-campaign`. Link the workflow until
  run IDs arrive, then `Queued · [Actions](url)` or `Running · [Actions](url)` with
  `<run URL>/attempts/<attempt>`, and the run's conclusion when it ends.

Show **Blockers** only for unresolved problems, linking affected runs and explaining recovery.
Close with **What's next** or 3–5 final findings, then a UTC **Snapshot** timestamp linked to this
Shepherd run. Reconcile counts and include all verified links before posting.

## Task configuration

```json
{
  "runtime": {
    "claude_version": "2.1.317",
    "effort": "high"
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```
