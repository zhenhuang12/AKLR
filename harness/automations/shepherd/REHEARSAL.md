# Rehearse an inference campaign from an Issue

A maintainer can opt in by setting the repository Actions variable `SHEPHERD_REHEARSAL_USER_ID` to
one trusted user's numeric GitHub ID. A user can read their own ID with `gh api user --jq .id`.
Leave the variable unset to keep both commands disabled. The workflows require the default branch
to be `main` and ignore pull requests, reruns and other accounts.

On an ordinary Issue, put one command on the first line of the body or a new comment.

| Command | What runs |
| --- | --- |
| `/shepherd-selftest` | CPU tests of baseline, comparison, keep or revert and final measurement. The reply links to the test run. |
| `/shepherd-simulate` | One simulated round of the registered default workload using the existing inference campaign. The reply links to the run and lists the job outcomes. |
| `/shepherd-simulate dsv41flash-fp4-tp4/mi355x/sglang/8k1k 48 0.1` | The same round with an explicit workload, concurrency and fractional goal. The last argument is optional. |

The test uses GitHub-hosted CPU minutes. The simulation runs from `main` with delivery disabled.
The existing campaign can create a request branch, artifacts and progress comments in this
repository. Its measurements are synthetic. A pass says nothing about GPU performance, live
profiling, model analysis or the usefulness of a proposed optimization.

## Check the command parser locally

Run from the repository root with Python 3.12, pytest, PyYAML, bash and jq. These tests use
synthetic events. They do not dispatch a workflow or send a comment.

```bash
python3 -m pytest -q harness/tests/shepherd/test_rehearsal_commands.py \
  harness/tests/shepherd/test_inference_rounds.py
```
