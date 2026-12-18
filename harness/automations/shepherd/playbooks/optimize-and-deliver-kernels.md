# Optimize and deliver kernels

Each target has one campaign across pods. KernelForge chooses techniques and when directions run out.
Shepherd schedules work, judges the user's goal and delivers the best eligible result.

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
  `gpu_minutes` is shared across all GPUs and pods (GPU-hours × 60). Money requires a rate.
  `campaigns_per_gpu` is a sequential ceiling. `max_rounds` counts native rounds across resumes,
  `loop_hours` bounds one invocation. Put roofline targets in the goal and require measured
  evidence. Only older Hyperloom baselines accept the optional `roofline_target` fraction.
- Save the request, comparisons, plan and decisions in the issue's working notes. Set
  `shepherd:running` once the request is ready for dispatch.

## Continue

Read `/tmp/gh-aw/agent/shepherd-campaigns/{progress,index}.json`, the accepted request, returned
evidence and PRs. Preserve the best validated and best deliverable results across resumes and
`rejected_attempts`. Keep incomplete history pending. Escalate an unrecoverable request via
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

Judge Reach even after native `gate_met` or `roofline_target_met`. Continue within limits if the
candidate fails delivery checks. Append finished slugs to `retired` on eligible Reach, direction
exhaustion, force stop or user limit, including targets awaiting delivery. A short launch window
affects new pods only. On closure harvest without dispatch.

## Launch

Backfill `launchable` targets every pass, untried first. Maximize independent pods within runner,
workspace and GPU capacity. Share sequentially only with owner permission, scarce capacity, equal
ranks and enough time. Resume time pauses alone even at zero KEEP. Missing checkpoints or uncertain
rounds block only affected targets. Resolve contention or orchestration failures before one safe retry.

Send one `run_on_safe` per pod with task `optimize-and-deliver-kernels`, issue, request_run_id,
workspace and JSON-string payload `{"targets":["blocks1"]}`. The scheduler binds the latest
checkpoint automatically. Use default model and longest pod unless otherwise requested.
Only for explicit GPU budgets allocate integer `gpu_minutes` from the unreserved balance,
at least ranks × min_minutes_by_count[group size − 1].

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

## Progress

The shepherd-dashboard workflow owns the status comment. It reads the recorded request,
Actions runs and campaign artifacts. Keep the target list, measurements and validation
records current. Put the delivery evidence and point comparisons in the draft PR.
Use an issue comment only to explain a final decision or ask for missing information.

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
