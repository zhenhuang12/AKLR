## What AKLR could take over in this sample

- Load: example-model, made-up numbers
- Framework: SGLang
- Origin: campaign/rank/example, not a measurement

**2 to hand out** (interface reuse 1, kernel needed 1), together at most 8.50% of the step; on hold 1, low gain 1.

Every gain is an upper bound and was not measured on a GPU; a profiled step is longer than one without the profiler.

| Priority | Question | Kind | Call site | Contract | At most of the step |
|---|---|---|---|---|---|
| P1 | Q1 | interface reuse | `ExampleMoE.select_experts` | `example_exact_topk@1.0` | 2.50% |
| P2 | Q2 | kernel needed | `ExampleAttention.project_queries` | `gemm@1.0` | 6.00% |

### Interface reuse: wiring alone reaches a kernel that is measured (1)

#### P1 · Q1 · ExampleMoE.select_experts
- **Upper bound of the gain**: at most 2.50% of the step, at most 2.25% of the whole request. It takes 4.50% of the step (540 us a step, 9.0 us a launch); step 12.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Call site**: `sglang/srt/models/example.py:318` `ExampleMoE.select_experts`
- **Arguments**: `scores` [240, 256] float32; `bias` [256] float32
- **How AKLR takes it**: contract `example_exact_topk@1.0`. Let the route pass the row counts that have a measured point.
  - Argument mapping: `{"scores": "scores", "bias": "bias", "topk": 8}`
- **Why it is not served now**: `aklr/plugins/sglang/example/routes.py:64`: the condition `if scores.shape[0] > 128:` does not let it through (scores.shape[0] = 240)
- **Once wired**: a measured point that passes exists and can serve
- **Cost**: One condition of one route.
- **Risk**: Other callers of the route see the wider condition as well.
- **Plugin rule**: ok. The framework function computes the bias, the groups and the selection.
- **Analysis**: The route asks for this contract, and its condition on the number of rows sends the call back.
- **How to verify**: Switch only this route in one and the same stack: first see in the log that the kernel serves, then compare the outputs, then the step time

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_decode
sglang/srt/models/example.py:318 ExampleMoE.select_experts
aiter/ops/topk.py:41 biased_grouped_topk
```

</details>

### Kernel needed: the contract takes the call, a kernel or its measurement is missing (1)

#### P2 · Q2 · ExampleAttention.project_queries
- **Upper bound of the gain**: at most 6.00% of the step, at most 5.40% of the whole request. It takes 8.00% of the step (960 us a step, 16.0 us a launch); step 12.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Call site**: `sglang/srt/models/example.py:210` `ExampleAttention.project_queries`
- **Arguments**: `x` [240, 5120] bfloat16; `weight` [1536, 5120] bfloat16
- **How AKLR takes it**: contract `gemm@1.0`. Add a route on the function that projects the queries.
  - Argument mapping: `{"a": "x", "b": "weight", "trans_b": true}`
- **Why it is not served now**: No route hangs on this function or on one that calls it. (`sglang/srt/models/example.py:210`)
- **Once wired**: a kernel, a point or a measurement is missing (no point for 240 rows)
- **Cost**: One route and one point.
- **Risk**: The weight is shared with the draft model.
- **Number formats**: the same. native: sums in fp32, writes bf16 (`aiter/ops/gemm.py:88`); AKLR: sums in fp32, writes bf16 (`aklr/ops/gemm/contract.py:30`)
- **Accuracy condition**: On the same inputs the new kernel's measured error must not be above the native kernel's, or it is not taken; passing the contract's bounds alone does not count (gemm@1.0: out: SQNR >= 45 dB). Compare every output against one reference with one metric. Margin: 5% of the native error, and 1 ulp more for a metric that takes a maximum. No tool measures the native kernel's error yet: that comes first
- **Plugin rule**: ok. The framework function reshapes, multiplies and splits the heads.
- **Analysis**: The contract takes the call: two dense matrices, one of them transposed.
- **How to verify**: Measure the kernel for these sizes on one GPU first, exact enough and no slower than the kernel that runs now; then wire the route and compare the outputs and the step time

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_decode
sglang/srt/models/example.py:210 ExampleAttention.project_queries
aiter/ops/gemm.py:88 gemm
```

</details>

### On hold, not handed out (1)

#### — · Q3 · ExampleLayer.normalize
- **Upper bound of the gain**: at most 0.50% of the step, at most 0.45% of the whole request. It takes 2.50% of the step (300 us a step, 5.0 us a launch); step 12.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Why it is on hold**: the independent review did not confirm it (The epsilon that the caller passes was not found in the source.); the error of the kernel that exists was never compared with the native one's (rmsnorm@1.0: normalized: error &lt;= 0.01 + 0.01 * |reference|)
- **Call site**: `sglang/srt/models/example.py:402` `ExampleLayer.normalize`
- **Arguments**: `x` [240, 5120] bfloat16
- **How AKLR takes it**: contract `rmsnorm@1.0`. Add a route on the layer's normalization.
  - Argument mapping: `{"x": "x"}`
- **Why it is not served now**: No route hangs here. (`sglang/srt/models/example.py:402`)
- **Once wired**: a measured point that passes exists and can serve
- **Cost**: One route.
- **Risk**: None known.
- **Plugin rule**: ok. The function picks the weight and the epsilon.
- **Analysis**: A normalization without a residual add.

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_decode
sglang/srt/models/example.py:402 ExampleLayer.normalize
aiter/ops/rmsnorm.py:57 rmsnorm
```

</details>

### Low gain, not handed out (1)

#### — · Q4 · ExampleHead.scale
- **Upper bound of the gain**: at most 0.00% of the step, at most 0.00% of the whole request. It takes 0.07% of the step (8 us a step, 4.2 us a launch); step 12.00 ms (baseline), launch floor 4.0 us. A bound, not a forecast
- **Call site**: `sglang/srt/models/example.py:455` `ExampleHead.scale`
- **Arguments**: `x` [8, 5120] bfloat16
- **How AKLR takes it**: contract `rmsnorm@1.0`. Measure the point.
  - Argument mapping: `{"x": "x"}`
- **Why it is not served now**: The route answers no_workload. (`aklr/plugins/sglang/example/routes.py:91`)
- **Once wired**: a kernel, a point or a measurement is missing
- **Cost**: One point.
- **Risk**: None known.
- **Accuracy condition**: On the same inputs the new kernel's measured error must not be above the native kernel's, or it is not taken; passing the contract's bounds alone does not count (rmsnorm@1.0: normalized: error &lt;= 0.01 + 0.01 * |reference|). Compare every output against one reference with one metric. Margin: 5% of the native error, and 1 ulp more for a metric that takes a maximum. No tool measures the native kernel's error yet: that comes first
- **Plugin rule**: ok. The route is there.
- **Analysis**: The route asks for the contract; the size has no point.

<details><summary>Sampled call stack, outer first</summary>

```
sglang/srt/model_executor/model_runner.py:2210 ModelRunner.forward_decode
sglang/srt/models/example.py:455 ExampleHead.scale
```

</details>

### The other hotspots

| Verdict | Questions | Kernel time |
|---|---|---|
| already served by AKLR | 1 | 65.0% |
| moves data, computes nothing | 1 | 3.8% |
| not decided: the evidence is not enough | 1 | 2.8% |

Not decided:
- Q7 (h07, 2.8%): The sample does not hold the shape of the second argument.
