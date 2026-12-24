# Shared capabilities of the automation

Only what gh-aw and GitHub Actions cannot cover belongs here. **To connect a scenario, read only `scenario.py` and
`progress/reporter.py`.** The rest is internal to the framework and called by `actions/` and `workflows/`.

```text
scenario.py           a scenario: what a Target is, how a Result ended, how a Scenario groups and reports them
progress/             progress during the execution, in the order the data flows
  reporter.py           scripts report stages and checkpoints
  publisher.cjs         uploads snapshots of the results directory and notifies the dashboard
  snapshots.py          reads snapshots, and restores results and checkpoints
  dashboard.py          shows the progress in the thread
  evidence.py           collects for Shepherd how all runs of a request stand and what they left
runs/                 the individual Worker runs
  worker_run.py         the state of a run and of a request: what ended, reached its goals, was admitted, was continued
  delegation.py         delegates no work twice, and decides when to wake Shepherd or start the next step
  command.py            pause, resume, cancel, retry
github.py             the GitHub API, and Markdown for comments
```

## Why gh-aw cannot replace it

| Capability | Reason |
| --- | --- |
| `scenario.py` | Workers do not run through gh-aw. Actions knows only whether a job succeeded, not its targets or whether they reached their goals |
| `progress/` | gh-aw does not see inside a Worker script, and its status comment covers only its own run. Only the JavaScript SDK can upload while a step runs, so `publisher.cjs` is not Python. Actions cannot select artifacts by version, hence `snapshots.py` |
| `runs/delegation.py` | `concurrency` only queues, `skip-if-match` searches only issues and PRs, and Work Queue needs gh-aw workflows as Workers and cannot be used together with the Ledger |
| `runs/command.py` | gh-aw has no output that cancels or reruns a run |

## Requests of several steps

By default a request has one Worker run at a time, ends when a run meets its goals and is continued at most 3 times. A
Worker opts in to being one step of a larger request, which Shepherd continues after a success too:

- It takes the input `step` and ends its `run-name` with `${{ inputs.step == 'true' && ' step' || '' }}`.
- Its `plan` job has `concurrency: {group: "shepherd-plan-${{ inputs.request || github.run_id }}", queue: max}`. The
  runs of a request are then admitted one after the other, each knowing the targets of those before.

A step may name the one that follows it in the input `then`, `{"workflow": ..., "targets": [...]}`. When its goals are met
and no other run of the request is working or waiting for Shepherd, `delegation.py` starts that step without Shepherd.

Steps with different targets run at once. Only 3 failed runs in a row stop the request, to ask a person. A goal left open
is no failure. `/shepherd pause|resume|cancel <request>`, with the request as the dashboard shows it, acts on all its runs.

Fixed processes (releases, stack upgrades) use only `github.py`. Kernel and inference optimization
use everything. Kernel retirement is not implemented yet.
