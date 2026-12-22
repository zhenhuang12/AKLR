---
name: diagnose-inference
description: Find what limits the throughput or latency of an LLM serving workload from its profiler traces - account for all of the step's time, locate each hotspot in the engine, explain why it is slow with evidence, and bound the end-to-end gain. Runs AMD's TraceLens on SGLang or vLLM traces and writes hotspots.json and a readable diagnosis. Use when given serving traces and asked where the time goes, what to optimize, or how much a faster part could give. It does not capture traces, run the workload or change code.
---

# Diagnose an inference workload

Input: the engine's traces of a steady window, the metrics measured without the profiler and their noise.

Result: `hotspots.json` for programs, and `diagnosis.md` for people. They say where the time goes and why. Who could make it
faster, and with what, is decided elsewhere.

Answer the questions in order. The most visible kernel is often not what limits the metric.

## 1. Fix the question

Name the metric, the workload and its concurrency. The model, precision, load and hardware are fixed. Take performance
numbers only from the run without the profiler, because profiling slows the server.

## 2. Check that the trace is complete

- Every rank has steps and GPU kernels, of prefill and of decode.
- With replayed graphs, the kernels of the graphs' own capture are there too.
- The kernels' time in a step fits the step's duration. A gap that no wait explains is lost data.

If a part is missing, set `complete` to `false`, say what is missing, and report only what the rest confirms.

## 3. Find the phase that decides the metric

Queueing, prefill, decode, or one disturbing the other? The mean and the P90 can have different causes. Total throughput at a
fixed concurrency follows the time of all steps. P90 TPOT follows the slow decode steps, often those that a prefill
interrupts.

Traces of single phases hold a number of steps that says nothing about the workload. Weigh the phases first: the steps each
takes for one request's tokens at this concurrency (the step annotations give the tokens of a prefill step, the metrics the
tokens that a decode step yields), times the duration of a step. The sum has to fit the time measured without the profiler.
Each `share` below is of that whole.

## 4. Account for all of the time

Run the skill of TraceLens, `TraceLens/TraceLens/Agent/Analysis/skills/analysis-orchestrator/SKILL.md`. Give it a config, so
that it asks nothing:

```yaml
analysis_mode: inference
output_dir: <workspace>/analysis
jobs:
  - name: prefill
    trace_path: <workspace>/traces/traces/<prefill trace of rank 0>
    capture_folder: <workspace>/traces/traces/graph_capture_profile
    platform: MI355X
  - name: decode
    trace_path: <workspace>/traces/traces/<decode trace of rank 0>
    capture_folder: <workspace>/traces/traces/graph_capture_profile
    platform: MI355X
```

Check the names with `docs/how-to/generate-perf-report-from-config.md` of the checkout. It runs locally, without a container,
in the virtual environment `venv`. Add its multi-rank communication report for the differences between ranks.

Then divide the wall-clock time of a step of each phase, each moment in one class, so that they add up to 100%:

| Class | Ask |
|---|---|
| GPU computation | Is each call needed? Limited by arithmetic, memory bandwidth or launches? |
| Communication | A slow transfer, or waiting for another rank? Could it overlap with computation? |
| Copies and data movement | Is the amount needed? Does it block computation? |
| GPU waits for the CPU | Which code makes it wait: scheduling, batching, Python, launches, synchronization? |
| GPU waits for another rank | Which rank is slow? The same one in every step? |
| No work | Is it the load itself, or a limit of the server? |
| Unknown | Which evidence is missing? |

List the time in which computation and communication overlap apart, and never add up the two. A communication kernel's
duration contains its wait: compare the same call on all ranks.

## 5. Locate

For each large class name the function of the engine that causes it, with file and line from the trace's stacks, its shapes
and dtypes, the calls in a step and the time of one. Join launches of one function into one hotspot.

## 6. Explain, and try to refute it

Too much work, slow work, or waiting? How far is it from the hardware's limit? State a cause that the trace could contradict,
then look for the contradiction: other shapes, other steps, other ranks. You cannot run an experiment. A cause that the
traces do not settle is a `hypothesis`, and `diagnosis.md` names the measurement that would settle it.

## 7. Bound the gain

`share` is the part of the metric's total time that the hotspot decides, not of the GPU's busy time. Work that something
else hides behind does not count. Removing the hotspot gives at most `1 / (1 - share) - 1`. `max_gain` is what is realistic
at the hardware's limit: 10% of the time made 1.3 times faster gives 2.4%. Mention hotspots below the noise only in
`diagnosis.md`.

With a diagnosis of the round before, check first that the time which was to shrink did shrink.

## Write the result

`hotspots.json`, the largest `max_gain` first:

```json
{
  "complete": true,
  "missing": "",
  "hotspots": [
    {
      "id": "moe-gate",
      "metric": "total_token_throughput",
      "where": "decode, GPU computation: the gate of every expert layer",
      "why": "three launches for each layer, each limited by its launch",
      "call_site": "sglang/srt/models/example.py:120 MoEGate.forward",
      "shapes": ["[48, 4096]", "[4096, 256]"],
      "dtypes": ["bfloat16"],
      "calls_per_step": 58,
      "share": 0.06,
      "max_gain": 0.04,
      "confidence": "confirmed",
      "evidence": "analysis/perf_report_csvs/..., rows ...: 58 calls, 41 us each, the same on all ranks"
    }
  ]
}
```

- `id`: a short slug. Keep the id of a hotspot that the round before had.
- `share`, `max_gain`: fractions of the whole. `confidence`: `confirmed` or `hypothesis`.
- Every text is filled in, and ids are unique.

`diagnosis.md`, at most two pages: the answer in two sentences, the table of all time, a paragraph for each hotspot with its
evidence, what changed since the round before, and what is unknown. No host names and no paths outside the workspace.
