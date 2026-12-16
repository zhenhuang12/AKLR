---
name: analyze-workload-profile
description: Identify the hotspots of a live AKLR benchmark server (benchmarks/agentx AgentX or benchmarks/e2e_perf), as engine code (SGLang, vLLM, aiter, AKLR functions), GPU kernels and host time, from torch profiler traces, and estimate their impact on request metrics. Use for workload profiling, slow TTFT or ITL, low serving throughput, or checking a claimed bottleneck or speedup.
---

# Analyze workload profile

Identify what accounts for time in the user's target metric, and capture it completely and correctly. A hotspot
is any piece of code the data shows to be slow: a function of sglang, vLLM or aiter with the kernels it
launches, a GPU kernel, or host work the device waits for. The analysis rests on the profile and the traces.
A kernel name alone is not a finding: say which engine function launches it. Report each hotspot with its
supporting measurements, its file and line, and its ops with shapes where known.
AKLR's benchmarks launch the server and the load, and you attach to that server: a diagnostic run that is
profiled in windows over its whole length, then an unprofiled baseline run of the same point.
[AgentX and InferenceX facts](references/inferencex.md) covers the AgentX client, selecting a point and what a
result may claim.

Run the tools with `python3 scripts/SCRIPT.py` from the skill directory. The capture and offline analysis use
the Python standard library, and standalone kernel timing uses PyTorch on the GPU. Each script accepts
`--help`. Write artifacts to the task's own directory.

## Attaching to a benchmark server

Start the point from `benchmarks/` in diagnostic mode, so that its server stays up for windows and is labelled
diagnostic:

- AgentX: `python3 -m agentx sweep --diagnostic --serving SERVING_JSON --hub HUB --out OUT ...`, a recipe point
  under the InferenceX AgentX client ([benchmarks/agentx](../../../benchmarks/agentx/README.md)).
- E2E Perf: `python3 -m e2e_perf sweep --diagnostic --plan PLAN_JSON --hub HUB --out OUT ...`, a fixed-sequence
  point of one group ([benchmarks/e2e_perf](../../../benchmarks/e2e_perf/README.md)).

Pass the `up.json` the diagnostic sweep writes as `--up up.json` to `describe_server.py` and
`observe_window.py`, or the server's base URL as `--url http://HOST:PORT`. `up.json` is a local JSON object:

| key | meaning |
|---|---|
| `url` | the server's base URL; a file without it is a run not serving yet |
| `role` | `diagnostic`, `baseline` or `acceptance`; with `--profile`, a file that has a `role` must say `diagnostic` |
| `framework` | `sglang` or `vllm` |
| `logs` | where the server and client logs are written |
| `profile_dir` | the server-visible profiler output directory; `observe_window.py` sends it as `output_dir` unless `--profile-arg output_dir=...` is given |

The scripts only read the file and connect to `url`. Run them where `url`, `/proc`, sysfs and the container
are reachable, normally on the benchmark node; a server reached only through a forwarded URL can still be
observed, but its host and process fields are listed under `missing`.

The server-side capture and trace tools apply to both benchmarks. `read_run.py`, `predict_gain.py` and
`compare_runs.py` read AgentX client results; for E2E Perf, use the benchmark's own client result beside the
server windows.

## Minimum deliverables

Deliver these three items together for every completed workload profile.

| Artifact | Contents |
|---|---|
| `baseline.json` | Measurements from unprofiled server windows or client requests outside profiling and trace export. Include both when available. Each window records its source, duration, throughput counter and available latency histograms. Client metrics require at least two eligible requests. It is the unprofiled server beside the profiled windows of the same run. The complete baseline an acceptance compares against is another run of the same point, never profiled: an ordinary sweep without `--diagnostic`, or one whose `up.json` has `role` `baseline` or `acceptance`. |
| Raw profiler traces | The original Kineto `*.trace.json` or `*.trace.json.gz` files for each captured window and rank. Keep them in the delivery directory so the recipient can open the timeline or rerun the reduction. |
| `hotspot.json` | The one handoff file. `hotspots` is what an optimizer acts on without reading anything else: one entry per hotspot over all windows, with its kind (`code`, `kernel`, `host`, `stall`), where it is (package, file, line, function, the frames above it), its stratum and the request metrics that stratum feeds, its share of a step, its kernels, its ops with shapes, the windows it was seen in, its status (`confirmed`, `seen once`, `overturned`), verdict, predicted gain and gaps. It also keeps each window's findings and kernel costs with relative paths to the traces in `by_window[].trace_files`, the windows in time, and which windows had stacks. `combine_windows.py --help` defines every field. |

`analyze_capture.py` assembles these artifacts and `report.html`. Each raw trace path resolves relative to
`hotspot.json`. If baseline measurements or a window's raw traces are missing, report the profile as incomplete
and identify the measurement still needed. When no window had Python stacks, `hotspot.json` says so and names
the command that takes one: its entries are then kernels and host time, with no engine function.

## From a kernel to the code

A plain profiled window says how much time a kernel takes. It does not say whose the time is: thirty short
elementwise and reduce kernels can be one Python function. Take at least one window with stacks and shapes for
every stratum that feeds the target metric, `observe_window.py --profile --profile-arg with_stack=true
--profile-arg record_shapes=true`. Stacks multiply the profiler's cost and the export's stall, so it is a
window of its own beside the plain ones, on the diagnostic run and never on a baseline run. Shares are stated
against the plain windows' anchored step; the window with stacks names the function.

`attribute_code.py` reads that window's traces, every rank together. The innermost open frame of engine code
(a file in a package directory named sglang, vllm, aiter or aklr; `--package` adds one) owns the kernels
launched under it and the host time during which the device is idle. Per stratum and function it reports
file, line, the frames above it, calls, device and host time, the kernels launched and the ops with shapes and
dtypes. Time under no engine frame is a row of its own. A kernel replayed from a CUDA/HIP graph is launched by
the replay, not by the function that built the graph: it is placed by its neighbours in the launch order of
the eager steps of the same window (prefill runs the same layers eagerly), and the document says how much was
placed by order, by kernel name alone, or not at all. A trace of the graph-capture pass taken with stacks
(`--graph-capture`) places every replayed kernel exactly.

## Attribute once, then drill

Start with one live window. Per device, the union of recorded device activity gives GPU-busy time. Inspect
kernel durations by phase and the launching thread's activity during GPU idle. Kernel durations can overlap
across streams. An idle interval with no host event needs additional evidence to locate its cause.

A window samples engine steps from the run. Steps of one kind form a stratum.
`reduce_trace.py` takes the stratum from the step span's name (a `name[MODE detail]`
span is one stratum per mode; any other name keeps its sizes in power-of-two bins) and ranks kernels inside
each. What the run as a whole spends is each stratum's time per step, times how many such steps the run took.
`combine_windows.py` weights kernel work per step by the server's step counts through the last profiled
window. For uncovered size classes it reports their share of steps and estimated amount (such as tokens).
Capture classes with substantial uncovered load, or state where the hotspot ranking is unknown.

| to learn | run |
|---|---|
| before the launch, what a relaunch would have to add; on the running server, what a capture can get, and the capture's commands with this server's own arguments | `preflight.py --launch FILE...` on the text that starts the server; `preflight.py --manifest manifest.json` once it runs |
| what the server runs on, once per server: GPUs, host, limits, the process tree with each rank's device, the software stack read where the server runs, the model's configuration, what could not be read; and, taken again after the last window and when the run has ended, the machine code the server wrote meanwhile under its temp directory, its home and each `--cache DIR` | `describe_server.py --up up.json --output manifest.json` (or `--url URL`) |
| the unprofiled server: request-phase means and percentiles, load level, and per second each GPU's busy share, memory, power, temperature and clock, every core, and the CPU of each server process and thread | `observe_window.py --url URL --seconds 30 --output DIR --manifest manifest.json --reason 'WHY NOW'`. Every window needs `--reason`, and `window.json` keeps it with the window's time. `--up up.json` in place of `--url` takes the server from the diagnostic sweep's file and refuses to profile any role but `diagnostic` |
| a window of a load level the earlier ones missed | the same, `--when 'SERIES_SUFFIX>=VALUE'`: it starts when the series gets there, and reports how much of the window stayed there |
| the same with the framework's torch profiler attached, leaving a trace per rank | use a new output directory and `--seconds 10 --profile`. With `--up`, SGLang writes to `profile_dir`; with `--url`, pass `--profile-arg output_dir=DIR` for a server-writable directory. vLLM uses the directory configured at launch |
| everything after the capture, in one command: each step below with the arguments the directory implies, to `report.html` | `analyze_capture.py DIR --traces TRACE_DIR [--run RESULT_DIR] --corpus TRACES.jsonl [--anchor REDUCTION WINDOW_JSON]`, DIR holding `manifest.json`, `run-start.prom` and a subdirectory per window |
| a window's wall split by stratum and idle, the host during idle, copies per direction, and one row per kernel with its total, its per-stratum interval, op and shapes, and its cross-rank floor | `reduce_trace.py TRACE... [--graph-capture CAPTURE_TRACE] --output reduction.json`, every rank of the window together |
| the Python frames under host time the trace does not name | `py-spy record --pid PID --duration 10 --format raw -o stacks.folded` (from a sidecar where the image has no sampler: `preflight.py` prints the command), then `reduce_stacks.py stacks.folded` |
| candidate library and source files for the top kernels | `locate_kernel.py --root DIR --reduction reduction.json --output located.json` where the server's files are. Repeat `--root` for each search directory |
| evidence for the hotspots and the next action for each check that did not pass | `verify_hotspot.py --reduction reduction.json --unprofiled U/window.json --profiled P/window.json --manifest manifest.json --output checks.json`. Repeat `--profiled` and `--reduction` per profiled window, starting with the window under test. Repeat `--unprofiled` for the plain windows, nearest first. Add `--anchor REDUCTION WINDOW_JSON` per host-only capture |
| a kernel's time alone on its captured case, by the clock and under the profiler, where the server runs | `reproduce_kernel.py --reduction reduction.json --kernel NAME --exec 'docker exec SERVER' --output standalone.json` on an idle device, then add `--reproducer standalone.json` to the verification command above |
| on every rank, each kernel's verdict (work, wait, not established) and the causes of lost time as findings, each with its class, bound on the unprofiled server, location and gaps; the rank the others wait for, beside its device's telemetry; what of the wall still has no name | `diagnose.py --reduction reduction.json --checks checks.json --manifest manifest.json --window PROFILED/window.json --output findings.json` |
| the engine functions a window's time belongs to, with the frames above each, its kernels and its ops with shapes | `attribute_code.py TRACE... [--graph-capture CAPTURE_TRACE] --output code.json`, every rank of a window taken with stacks and shapes |
| the hotspots over every window as one list to act on, each window's findings, run-wide kernel estimates and uncovered size classes | `combine_windows.py --profile P/window.json reduction.json findings.json --code P code.json --window U/window.json --trace-file P traces/rank0.trace.json.gz --output hotspot.json`. Repeat `--profile` per profiled window, `--code` per window with stacks, `--window` per plain window and `--trace-file` per raw rank trace in the delivery directory. Add `--run-start run-start.prom` and `--prediction prediction.json` when available |
| the analysis as a comment for an issue: one figure (where one step's time goes, a bar per hotspot with its function, file and heaviest kernel, under the baseline, the step's time and the windows), a table of at most five hotspots and the link of the report | `hotspot_summary.py --hotspot hotspot.json --metric METRIC_PATH [--baseline baseline.json] --figure hotspots.svg` writes the figure, and the same without `--figure` and with `--image URL [--report URL]` prints the comment: the same two commands after every window. What both follow: [the style of a comment](references/comment-style.md) |
| the run as its client saw it: AgentX's metrics as InferenceX computes them, and over the requests outside profiling, tails, turns and sessions, time slices with the worst ones, effective concurrency and the lanes' busy share, the server's metrics over the whole run, the requests in flight during a window, the kernels compiled meanwhile with the requests that met them, what each first token waited behind another's, and what the replay holds beyond the run | `read_run.py RESULT_DIR --window DIR/window.json ... --manifest manifest.json --corpus TRACES.jsonl --output run.json`, during the run or after it, with every window of the run and the dataset the client replayed; RESULT_DIR is the AgentX point's `agentic/` directory, the one holding `aiperf_artifacts/` |
| what each finding is worth in AgentX's metrics (TTFT, end-to-end and per-token latency, interactivity, throughput and per GPU, qps): the baseline, the bound if its cause were removed, what-ifs and the load regime | `predict_gain.py --run run.json --findings findings.json ... --hotspot hotspot.json --output prediction.json`, with the findings of every profiled window |
| the prediction one experiment is held to, for the findings its mechanism addresses together | the same, `--experiment ID,ID --metric latency.itl.mean`, and when the part's speedup was measured `--evidence BEFORE.json AFTER.json`, two `reproduce_kernel.py` documents of the finding's kernel on one case, as served and as it would run (or `--speedup S --evidence WHERE`) |
| what the experiment measured: equal work, each metric against baseline spread, the prediction's verdict and a screen of the first minutes | `compare_runs.py --baseline RUN ... --candidate RUN ... --prediction prediction.json --screen 240 --output comparison.json`, using the experiment prediction and each side's result directories or `run.json` files. Add `--comparison comparison.json` to the verification command. |
| the hot kernels as one sheet for whoever takes a kernel further: share of the work with the cumulative share, family, time per call in the server and alone, verdict, cases with shapes, dtypes and calls, library and source, the device's facts, and what a roofline still lacks | `kernel_sheet.py --reduction ... --findings ... --located located.json --standalone standalone.json --manifest manifest.json --hotspot hotspot.json --output kernels.json` |
| all of it on one page for the user: its statements in short; the hotspots handed on with the code behind them; one row per cause over every window, with the measurement behind it, its range over windows and ranks and its predicted gain; stalls and compilations as what they are; kernels, framework with an icicle of the stacks, the run and each window in time, ranks beside devices, load regimes, checks with each stratum's anchor; each experiment as what was predicted and what was measured; what has no name, and what is missing with the command that writes it | `render_report.py DIR --output report.html`: one static file, documents recognised by what they hold |

The first six rows are the whole path from a launch command to the report, the window with stacks included. `analyze_capture.py` prints each
command it runs: run a step by hand when it needs other arguments, and all of it again after adding a document
(the finished run, a located kernel, a kernel run alone, which also reaches the checks of the windows ranking it).
It pairs a trace with a window by the file's modification time. Use the original trace directory or a copy
that preserves modification times.

## Evidence a hotspot needs

Report `verify_hotspot.py`'s table with every row, `not run` included, and what each warning does to the claim.

- **Closure** reports unnamed device time and unnamed idle time relative to the profiled trace wall, plus the
  fraction of summed device-event time in the ranked kernel table.
- **Timestamps** checks same-stream overlap and the fraction of device events with a recorded launch.
- **Distortion**: the profiled window against an unprofiled one beside it.
- **Anchor**: per stratum, the unprofiled time of its step: from the server histogram that reads the trace's
  step period in the profiled window, at that window's load; for a stratum no histogram times (prefill on
  vLLM), the shortest step of its size class in a capture of host activity alone, itself proven unprofiled.
  `diagnose.py` states kernel work against it; a stratum without one keeps the profiled window's shares.
- **Agreement**: two independent instruments give the same GPU busy share, each trace beside its own device.
- **Stability**: the top kernels' device time per step holds across ranks and across a second window, or the
  difference is explained by load. A hotspot is stated for a load regime: batch size, context length, cache
  state.
- **Interval**: each top kernel's time per call with its 95% interval, tested where the interval was not made:
  on the other ranks of the window and, as the hold-out, on a second window that holds the same stratum. A
  kernel outside it, or with a wide interval, has no fixed cost per call established: it waits inside itself or
  its input varies, and its share does not measure its work. Compare kernels across windows by time per call; a
  share has every other kernel, a waiting one included, in its denominator. The interval says how well one
  kernel's cost is known; it does not order two kernels' totals, which also depend on calls per step.
- **Coverage**: how much of the run's load distribution the profiled windows share together, by observations and
  by the amount they carry, and the range they miss most. Capture the missed range, or say the hotspot is not known
  there. Save one `/metrics` scrape when the measured phase begins and pass it as `--run-start`, so that the run
  excludes warm-up.
- **Counterfactual**: for the part you would optimize, predict the end-to-end change before changing it
  (`predict_gain.py --experiment`), measure both sides unprofiled, and hold one against the other at equal work
  (`compare_runs.py`). A share is a lead until this agrees.
- **Reproducer** checks that the standalone case launches the same kernel and compares its clock time with
  the in-situ trace time for that phase. If the op launches multiple kernels, the script estimates each
  target launch's time from the op's clock time and the target's share of profiled device time.

## What you cannot know from first principles

Before the launch, since these cost a relaunch later: `preflight.py --launch` reads them off the launch text
(for SGLang 0.5.22 and vLLM 0.33: metrics, the profiler route and its directory, the flags that record ops and
shapes of graph-replayed kernels, what makes an export stall, ptrace for stacks), each with what the profile
loses without it. What no flag decides:

- Profile a diagnostic run. The device tracer can lengthen cross-rank waits and exporting the trace can
  stall the server. Measure distortion on this workload and use an unprofiled run for end-to-end metrics:
  a `--diagnostic` sweep for the one and an ordinary sweep for the other, with the same point, recipe, AKLR
  commit, image and client.
- What a capture costs is chosen. SGLang takes activities, stacks and shapes per request (`--profile-arg`),
  stacks and shapes on unless told not to (`observe_window.py` tells it); stacks multiply the export's stall.
  vLLM takes them at launch: its anchor capture is a second launch of the recipe on the same load. Host
  activity alone (`activities=["CPU"]`) holds strata, steps and sizes, no kernel: on several ranks it can
  leave the steps as served, the stretch coming with the device tracer, which the anchor check proves or not.
- A case says where it is from (`cases_from`): the window's own op; the capture pass, by position in the
  replayed graph; the capture's superset by name (`capture_calls`), for a replay found in no captured pass; or
  an eager phase of the same trace, which gives the op and never the shapes (vLLM without a capture trace).

Choosing windows, over the whole run and not in one burst, each with the reason it is taken now:

- AgentX's replay opens with a warm-up that is not the workload: cache-pressure requests of one output token,
  nearly all prefill. Its log names the phase change; profile after it.
- Prefill and decode can have different hotspots, and long-context prefill steps are rare. One window seldom holds
  enough of both: read the strata table, and use `--when` on a waiting or prefill series to catch the one that
  is missing.
- Agentic load is bursty: the number of running requests can change severalfold between adjacent windows. Pick
  windows by the running-request gauge, and put the unprofiled window next to the profiled one.
- SGLang counts generated tokens when a request finishes. Over seconds, read work from the per-token
  histogram's count (`--throughput-suffix inter_token_latency_seconds_count`).
- Collect stacks and shapes in a separate window, one for each stratum that feeds the target metric (use
  `--when` to catch a rare one). Stacks stretch host time and the export, and native stack sampling can pause
  the scheduler: rank by the plain windows, name the code by the window with stacks.
- `profile_by_stage` closes the prefill capture at the first decode step, so mixed traffic yields a few prefill
  steps however many were asked for. A plain start and stop keeps prefill and decode interleaved as served.

Reading the result, kernels first:

- A kernel that waits inside itself reads as busy GPU, and a profiler can lengthen the wait. `diagnose.py`
  takes a kernel as work only on a measurement: the same time on every rank call by call, or a step that fits
  its unprofiled time with the kernel's cost held in a second window. A matching standalone reproducer can
  also establish work. Rank by `bound_ms` and the verdicts. A single rank lacks the cross-rank floor.
  Without an unprofiled anchor, the trace alone cannot establish the kernel's share of an unprofiled step.
- Short kernel calls can cluster near the tracer's timing floor. Compare standalone clock and profiler
  measurements on the captured case before using a short call's duration to predict a gain.
- A captured shape does not say that an operand is a view, or one weight of many: transposed, the same
  `aten::mm` shapes launch another kernel, and one weight repeated reads warm. An attention kernel's case is
  its batch: its time can follow the summed context or the longest. `reproduce_kernel.py` names the launches.
- Read the `tail` row before trusting a short table: with the waits taken out, the kernels outside it can be
  the second largest row. `kernel-fragmented` is the same time seen by call length; never add the two.
- When events overlap on one stream, `reduce_trace.py` clips each event at the next start. Treat the affected
  duration as an upper bound only if the starts are accurate and the profiler recorded the end late.
- `locate_kernel.py` searches identifiers under the supplied roots. Confirm a match against the implementation
  or loaded library. If the search misses, report the source as unknown and give the captured op if available.

The host:

- A synchronize call or blocking copy can show up as a hot Python frame while the host waits for the GPU.
  GPU-idle intervals help locate host delays. Host work can also delay an individual request while the GPU
  serves another, so check request timing before attributing TTFT.
- For a long GPU-idle interval under one host op, inspect which ranks stalled and whether the stall also
  appeared in a host-only capture. `diagnose.py` labels the stall `compile-bound` when the manifest records
  a machine-code write during it. `read_run.py --manifest` links compilation intervals to requests, and
  `predict_gain.py` reports their estimated impact as `compile-bound-run`. A relaunch can use a different
  compiler cache. Pin the cache directory when testing reuse (`TRITON_CACHE_DIR` for Triton).
- The trace sees the threads the profiler was started in. Text work in other threads and processes
  (tokenizer, detokenizer, HTTP front end) shows only as GPU idle under no host event: sample those, one
  process per run (`--subprocesses` over an engine and all its ranks falls behind and holds the server up).
- A copy's direction is what its runtime call asked for. The device event of a device-to-host copy was
  labelled DtoD on ROCm; `reduce_trace.py` corrects it when the trace recorded the call's arguments.

Ranks, clocks and the run:

- Each rank has its own trace. Summing durations over ranks gives device time. To match a trace to physical
  GPU telemetry, join its PID to the manifest's per-process device memory where available.
- A trace's `start_unix`, a window's `started_at_unix` and client request timestamps allow a time-based join.
  Check clock alignment when the client and server run on different hosts. This join identifies requests in
  flight during the window.
- vLLM observes its per-request histograms when the request finishes: in a ten-second window they time
  requests whose prefill ran before it. Only a histogram observed per step or per token anchors a step.
- Under speculative decoding a step emits several tokens, so a per-token histogram reads a fraction of the
  step: `verify_hotspot.py` takes `inter_token_latency_seconds` times the `spec_accept_length` gauge of the
  same window, by the median token. A slow step, observed a few times in a window, is anchored by the
  histogram that observed as often as it stepped, read in the unprofiled window beside it from five
  observations on.
- A profiled run reports the profiler too: the requests caught in an export dominate its tails and are its
  worst time slices. Give `read_run.py` every profiled window and predict from `outside_profiling`, or from
  an unprofiled run.
- The AgentX replay walks a corpus in a closed loop with think time, so a faster server is sent other
  requests: later turns and other sessions, of other sizes. The client also pulls every waiting request up
  when nothing is in flight for 10 s, and drops what is unanswered when its grace period ends. Rates are
  therefore predicted by replaying the lanes over the corpus (`--corpus`: `traces.jsonl` in the client's
  download of the dataset); without it no rate is predicted. Compare latencies on the requests both ran.
- A bound is the cause removed entirely, not a forecast; an expectation needs a measured speedup of the part
  at hand, is one experiment's, and holds at the load of its case: a faster server holds fewer requests at
  once, and a kernel whose time follows its batch then has another speedup. Findings add unless `overlaps`
  names them. A first token that waited behind another's waited for that request: score it by `latency.ttft_own`.

## Hotspot handoff

`hotspot.json` is what is handed on, with `baseline.json` and the traces it lists: whoever optimizes reads its
`hotspots` and opens the traces, not a comment. A hotspot is ready to act on when its status is `confirmed`:
seen in two or more windows with no failed closure or timestamps check, or, for a function named by one window
with stacks, when the kernels that carry its device time are confirmed. An `overturned` entry was contradicted
by a later window and stands for nothing. Its `feeds` say which request metrics its stratum reaches: act on a
hotspot whose stratum feeds the metric to be improved.

Behind each entry stand the window documents. A window's findings document adds the trace's integrity and
distortion, the anchored steps, every kernel's verdict with its evidence, every rank beside the first, what
has no name yet, and one finding per cause of lost time, classed as load that never reached the server, host
work, a compilation at a first use, launch overhead, transfers and waits, a heavy kernel, one that waits for
other ranks, or time spread over many short calls. `diagnose.py --help` defines the classes and fields. An id
of a finding is its window's: one cause can be `kernel-heavy-1` in one window and `kernel-heavy-2` in the
next; `hotspot.json` and the report show it as one entry over the windows, and `--experiment` takes the ids of
the first `--findings` file. Keep each window's `findings-<window>.json`, its reduction and, for a window with
stacks, `code-<window>.json` beside `hotspot.json`, with the manifest (launch command, environment, versions,
devices), `run.json`, `prediction.json` and the checks table. `kernels.json` goes to whoever takes a kernel
further, a roofline analysis or the kernel's own harness: it needs nothing else, and each row says what it
still owes.

A hotspot is a lead until its counterfactual agrees, and a kernel entry says heavy, not slow. It names the
time and the code and not the fix: what to change is the optimizer's to derive.

On an issue the analysis is one comment, edited in place: what `hotspot_summary.py` prints, one figure and
a short table, with the link of `report.html`. It is not a log of the windows, and no number in it is typed by
hand.

Give the user the minimum deliverables and `report.html`. Report the target and workload, the baseline in AgentX's metrics, the hotspots
with their checks, each finding's predicted gain with its interval and its basis,
what stayed unobserved (the report's last sections), and the next experiment with the prediction it is held to.
