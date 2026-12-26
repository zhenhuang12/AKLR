# One sample in, one evidence pack out, or a refusal that says what is missing

```bash
pack.sh <capture> <new output dir> --tree <AKLR checkout> (--campaign <dir> | --evidence-only) [--phase prefill|decode]
python3 -B pack.py <capture> <AKLR tree> <sglang or vllm dir> <aiter dir> <new output dir> (--campaign <dir> | --evidence-only)
python3 -B check.py <capture> --tree <tree> --aiter <dir> (--sglang <dir> | --vllm <dir>)   # the completeness gate alone
python3 -I coverage.py <trace with stacks and shapes>... [--captures <dir>]                  # standard library only
```

A source directory is the one that holds the package (`sglang/`, `vllm/`, `aiter/`). `pack.sh` takes the two source
directories from `<capture>/sources.json` (`{"sglang" or "vllm": ..., "aiter": ..., "aiter_stack": ...}`, paths
inside the capture). Exit codes: 0 written, 3 refused (the output holds only `check.json`), 2 called wrong.

## What of a sample is trusted

A sample is data from somewhere else. The code of the AKLR tree is run (its routes and contracts are asked), so the
tree is the caller's `--tree` and nothing in the sample can name it; `sources.json` may record the served one
(`{"tree": {"path": ..., "commit": ...}}`), and another commit is noted in `check.json`. The sampled engine and AITER
sources are parsed as text, never imported. A file name in the sample, or a link in it, that leads outside its folder
is not read and the sample is refused; engine or AITER sources outside the capture are read only when you name them to
`pack.py` or `check.py` yourself.

`--campaign` names the directory with the analysis task and the answer checker (`agent/TASK.md`,
`agent/answers.schema.json`, `check/`). Without it, `--evidence-only` writes the evidence alone.

## Try it without a GPU

Run from the root of a Git checkout on Linux with Bash, GNU coreutils and the Python packages listed below.
The generator uses invented kernel timings and the checkout's actual line numbers. Regenerate the sample when
switching checkouts. Omit `--prefill` to generate decode alone.

```bash
(
  set -eu
  evidence=harness/automations/shepherd/scripts/discover/evidence
  out=$(mktemp -d)
  python3 -B "$evidence/tests/synthetic.py" "$out/sample" --tree "$PWD" --prefill
  bash "$evidence/pack.sh" "$out/sample/capture" "$out/pack" --tree "$PWD" --evidence-only
  (cd "$out/pack" && sha256sum --check --quiet SHA256SUMS)
  cat "$out/pack/phases.json"
)
```

Expect six synthetic hotspots per phase. These counts describe the inputs available for analysis.
The sample has no measured kernel results. Keep generated packs local. Paths and source details in these files
can identify the sampling environment.

## Samples that are read

| Layout | Told by | Times from | Stacks and shapes from |
|---|---|---|---|
| the worker's `profile` output | `manifest.json` and `traces/` | these traces | the same; a replayed graph by position in its capture |
| `capture.json` | the file | the same | the same |
| two-window eager | `graph_mode: eager`, windows with `kind` | the window without stacks | the window with stacks |

A vLLM sample is read from the two-window eager capture alone. That reading has been verified on one real capture, a
single card's prefill; its decode and more cards have only passed synthetic samples.

## What refuses a sample

Versions (stack frames against the given sources; every AKLR kernel that ran must be in the tree by its source hash;
measured values must apply), steps, ranks, stacks, shapes, cut files, lost GPU records (below), the plugin interface
and switches, agreement with the serving recipe, graph replays against their captures (names, length, one stream), and
at least 95% of the kernel time AKLR did not dispatch with readable argument shapes. A two-window capture also needs one server process
that was not restarted, one load per pair of windows, and 95% of the timed launches matched. Nothing is filled in:
what is missing is named with what would supply it.

**GPU records.** A card with no kernel record at all is refused, and so is a kernel launch without one. A replayed
graph may rightly have none: SGLang's piecewise prefill graphs have empty segments. A graph is told by its place among
the graph launches of a step of one kind; where it has a kernel in any step of any card, a replay without one has lost
the record. Where it never has one, and other graphs of those steps do, it is taken as empty and said in `check.json`.
A record lost at the same place in every step of every card cannot be told from an empty segment by this.

A launch is AKLR's only where a frame under `aklr/core/runtime/` is open around it, the vLLM hook wrapper excepted:
that one is also on the stack of calls handed back to vLLM.

## What is written

`<out>/check.json`, `phases.json`, `SHA256SUMS`, and per phase `evidence/` (fields in `FORMAT.md`), and with a
campaign `TASK.md`, `prompts/`, `answers.schema.json` and `check/`. The same input gives the same bytes. `<out>` is
built beside itself under a name of the run's own and moved into place whole; an `<out>` that holds anything is left
as it is (exit 2), and so is a `check.py --json` file.

A capture can include records from the [route probe](https://github.com/zhenhuang12/AKLR/pull/183).
In their absence, `route_attributes.json` says which evidence is missing. A reviewer cannot infer the branch
inputs or the return location of a route from a stack frame alone. Use an independent baseline for timing.

With `AKLR_AITER_PLUGIN=1`, the manifest records the requested setting. The gate checks the actual
provider against the serving processes' records in `processes/process.<pid>.json` or the dependency
check in `server/preflight/runtime_check.json`. Without process evidence or a confirming route log,
the gate refuses the sample. A conflicting record is also a reason to investigate. The collector is a
separate change. Keep process records local because they may contain file paths.

## Needs

Use Python 3.12, `PyYAML`, `packaging`, CPU or GPU `torch`, and the dependencies of `aklr` in the trusted
checkout. The packer queries its routes and contracts. Traces are read in one process each (up to 8).

## Tests

```bash
python3 -m pytest -q harness/automations/shepherd/scripts/discover/evidence/tests
```
