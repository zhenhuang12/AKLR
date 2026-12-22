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
runs/                 the individual Worker runs
  worker_run.py         the state of a run: whether it ended, reached its goals, was admitted
  delegation.py         delegates a request only once, and decides when to wake Shepherd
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

Fixed processes (releases, stack upgrades) use only `github.py`. Kernel optimization uses everything, with a simulated
Worker for now. Inference E2E and kernel retirement are not implemented yet.
