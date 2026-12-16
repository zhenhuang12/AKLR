# AgentX and InferenceX facts

AKLR's [AgentX benchmark](../../../../benchmarks/agentx/README.md) takes its serving recipes from reviewed
InferenceX or cookbook sources and runs InferenceX's `infx.bench agentic` client against the server it starts.
The InferenceX checkout in the benchmark image is the authority for the client: its `AGENTS.md`,
`inferencex-e2e/docs/launcher.md` and `docs/agentx-standalone.md`. AKLR's benchmark code is the authority for
how a point is launched.

## Launching

AKLR's benchmark launches the server and the load; this skill attaches to what it launched.

| what | where |
|---|---|
| one AgentX point, profiled | from `benchmarks/`, `python3 -m agentx sweep --diagnostic --serving SERVING_JSON --hub HUB --out OUT ...` |
| one E2E Perf group, profiled | from `benchmarks/`, `python3 -m e2e_perf sweep --diagnostic --plan PLAN_JSON --hub HUB --out OUT ...` |
| the server to attach to | the diagnostic sweep's `up.json`, passed as `--up`; or its base URL, passed as `--url` |
| server flags and environment of an AgentX point | `launch.command` and `launch.env` of the point in `benchmarks/agentx/recipes/**/serving.<model>.json` |
| AgentX source of a recipe | `recipe_source` in `benchmarks/agentx/agentx.yaml`; an InferenceX source names `repo`, `ref` and `config_key` |
| logs of a point | `server.log` and `client.log` in `attempts/<attempt-id>/<mode>/points/<exp-name>/`, or `logs` in `up.json` |
| AgentX client result | `agentic/` in the point directory: `aiperf_artifacts/profile_export.jsonl` and the result JSON |

- AKLR off and AKLR on are separate modes of the same point. Compare a diagnostic run only with another
  diagnostic run, and a measured run only with a measured run of the same mode, AKLR commit, recipe and image.
- `observe_window.py --up` sends `profile_dir` as SGLang's profiler `output_dir` unless
  `--profile-arg output_dir=...` is given. vLLM takes its profiler directory from its launch arguments: before
  a launch, give the point's server command to `scripts/preflight.py --launch`, which says what a profile of that
  launch can and cannot get.
- InferenceX's own `Profile` workflow covers fixed-sequence-length points only. AgentX has no native profiling
  pass, which is why the profiler is attached to the live server during the replay.
- One server deployment measures one concurrency (`CONC`); another concurrency is another launch.
- Replay length is `DURATION`. AKLR's recipes require `AIPERF_EXPERIMENTAL_FAST=0`; `agentx plan --duration`
  and `sweep --duration` override the duration for a smoke run.
- The corpus follows the model prefix (`infx/bench/agentic/traces.py`): the 256k-capped corpus for a few
  families, the uncapped one otherwise. Its smallest trace needs about 44k tokens of context, so a model with
  a shorter window replays nothing.
- The replay is a closed loop with think time (`agentx-harness`, `aiperf/timing/strategies/
  agentic_replay.py`): `CONC` lanes each hold a session tree, a root session and its subagents. A turn is sent
  its trace's end-to-start delay after the previous response returned (capped at 300 s per trace), a parent
  waits for its subagents, a lane starts the next session as soon as a tree ends, and time with nothing in
  flight is cut to 10 s: every waiting request is pulled up. The session trees are the corpus's traces whose
  every request fits `--max-context-length`, in the corpus's order; the first begin mid-trace. A request
  still unanswered when the grace period after the duration ends (30 s) is in no record. Effective
  concurrency is therefore far under `CONC` on a fast server, and a faster server is sent requests a slower
  one never reaches: what a run reports as throughput depends on their sizes (`scripts/read_run.py --corpus`
  lists them; the corpus is `traces.jsonl` in the client's download, under the Hugging Face cache). AIPerf's
  aggregate records the pacing of the run under `input_config.phases` and the dataset under
  `input_config.datasets`.
- AIPerf scrapes the server's Prometheus endpoint (`AIPERF_SERVER_METRICS_URLS`) into
  `aiperf_artifacts/server_metrics_export.json`: the whole run's metrics, at the client's cadence.
- A result directory fills in two steps. During the replay it holds `aiperf_artifacts/profile_export.jsonl`,
  one record per finished request with its ids, times and token counts; the result JSON with `request_metrics`,
  AIPerf's aggregate, its time slices and the server-metrics export appear when the replay ends. A run that is
  interrupted keeps the records only. `scripts/read_run.py` reads either state and computes `request_metrics`
  from the records by the definitions of `infx/results/agentic/request_metrics.py`: warm-up and failed requests
  left out, percentiles by linear interpolation, interactivity as the reciprocal of each per-token statistic.
- E2E Perf uses InferenceX's fixed-sequence `benchmark_serving` client. The server-side scripts work on it;
  `read_run.py`, `predict_gain.py` and `compare_runs.py` read AgentX results.

## Selecting the point

An AgentX run is one model, target and framework from `benchmarks/agentx/agentx.yaml`. `python3 -m agentx plan`
writes its `serving.json`; `--points ARM:CONC` narrows a smoke run to recipe points of one run. An E2E Perf run is
one group from `benchmarks/e2e_perf/e2e.yaml`; `python3 -m e2e_perf plan` writes its `plan.json`. Profile the
same point the measured comparison uses.

## What a result may claim

- **Diagnostic or measured.** Profiling perturbs the run it attaches to. A run with a profiler window, a
  shortened duration, a changed corpus or an added server flag is diagnostic: label it, and keep it out of
  comparisons with measured runs.
- **The baseline is the selected recipe as it is**, enabled optimizations included. Turning a feature off and
  on again shows a mechanism, not an improvement over the recipe.
- **An end-to-end claim needs equal work**: the same requests, token counts, cache state and concurrency on
  both sides, unprofiled, with the spread of repeated baseline runs known first. Greedy sampling with a fixed
  seed does not make outputs repeat across batch compositions.
- **The native result gate checks request and error counts**, not output quality or equal work.
- **A production-useful change to an InferenceX recipe needs its engine's cookbook to document it** before the
  InferenceX change merges (`inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md`). A local win does not waive that; say
  which of technical result, baseline match, cookbook coverage and official acceptance you established.
