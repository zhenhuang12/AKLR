## What AKLR could take over in this sample

- Load: example-model, made-up numbers
- Framework: SGLang
- Origin: campaign/rank/example, not a measurement

**2 to hand out** (interface reuse 1, kernel needed 1), together at most 5.60% of the step; on hold 0, low gain 0.

Every gain is an upper bound and was not measured on a GPU; a profiled step is longer than one without the profiler.

| Priority | Question | Kind | Call site | Contract | At most of the step |
|---|---|---|---|---|---|
| P1 | Q2 | interface reuse | `ExampleMoE.select_experts` | `example_exact_topk@1.0` | 2.73% |
| P2 | Q1 | kernel needed | `ExampleAttention.project_queries` | `gemm@1.0` | 2.87% |

### Interface reuse: wiring alone reaches a kernel that is measured (1)

#### P1 · Q2 · ExampleMoE.select_experts
- **Upper bound of the gain**: at most 2.73% of the step, at most 0.27% of the whole request. It takes 3.00% of the step (2700 us a step, 45.0 us a launch); step 90.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Note**: 20% of this time runs beside the main stream; saving it may not shorten the step
- **Call site**: `sglang/srt/models/example.py:318` `ExampleMoE.select_experts`
- **Arguments**: `scores` [8192, 256] float32; `bias` [256] float32
- **How AKLR takes it**: contract `example_exact_topk@1.0`. Hang the decode route on prefill too.
  - Argument mapping: `{"scores": "scores", "bias": "bias", "topk": 8}`
- **Why it is not served now**: The route is registered for decode only. (`aklr/plugins/sglang/example/routes.py:52`)
- **Once wired**: a measured point that passes exists and can serve
- **Cost**: One registration.
- **Risk**: None known.
- **Plugin rule**: ok. The framework function computes the bias, the groups and the selection.
- **Analysis**: The contract takes the call and has a measured point for 8192 rows.
- **How to verify**: Switch only this route in one and the same stack: first see in the log that the kernel serves, then compare the outputs, then the step time

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_prefill
sglang/srt/models/example.py:318 ExampleMoE.select_experts
aiter/ops/topk.py:41 biased_grouped_topk
```

</details>

### Kernel needed: the contract takes the call, a kernel or its measurement is missing (1)

#### P2 · Q1 · ExampleAttention.project_queries
- **Upper bound of the gain**: at most 2.87% of the step, at most 0.29% of the whole request. It takes 6.00% of the step (5400 us a step, 90.0 us a launch); step 90.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Out of reach**: a change here reaches 50% of h01, and the bound counts only that; the other launches come from other functions, or are calls the contract does not take
- **Call site**: `sglang/srt/models/example.py:210` `ExampleAttention.project_queries`
- **Arguments**: `x` [8192, 5120] bfloat16; `weight` [1536, 5120] bfloat16
- **How AKLR takes it**: contract `gemm@1.0`. Add a route on the function that projects the queries.
  - Argument mapping: `{"a": "x", "b": "weight", "trans_b": true}`
- **Why it is not served now**: No route hangs on this function or on one that calls it. (`sglang/srt/models/example.py:210`)
- **Once wired**: a kernel, a point or a measurement is missing
- **Cost**: One route and one point.
- **Risk**: The weight is shared with the draft model.
- **Accuracy condition**: On the same inputs the new kernel's measured error must not be above the native kernel's, or it is not taken; passing the contract's bounds alone does not count (gemm@1.0: out: SQNR >= 45 dB). Compare every output against one reference with one metric. Margin: 5% of the native error, and 1 ulp more for a metric that takes a maximum. No tool measures the native kernel's error yet: that comes first
- **Plugin rule**: ok. The framework function reshapes, multiplies and splits the heads.
- **Analysis**: The same product as in decode, with 8192 rows.
- **How to verify**: Measure the kernel for these sizes on one GPU first, exact enough and no slower than the kernel that runs now; then wire the route and compare the outputs and the step time

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_prefill
sglang/srt/models/example.py:210 ExampleAttention.project_queries
aiter/ops/gemm.py:88 gemm
```

</details>

### The other hotspots

| Verdict | Questions | Kernel time |
|---|---|---|
