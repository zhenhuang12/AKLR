## What AKLR could take over in this sample: all phases

- Load: example-model, made-up numbers
- Framework: SGLang
- Origin: campaign/rank/example, not a measurement

**decode: 2 to hand out (interface reuse 1, kernel needed 1), 0 to compare first, on hold 1, low gain 1; prefill: 1 to hand out (interface reuse 0, kernel needed 1), 1 to compare first, on hold 0, low gain 0**

By priority, then by the most each could take off a whole request.
Every gain is an upper bound and was not measured on a GPU. The report of each phase has the call stack, the arguments, the wiring, the reason, the cost and the risk of each question.

| # | Priority | Question | Phase | Kind | Call site | Contract | At most of the step | At most of a request | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | P1 | Q1 | decode | interface reuse | `ExampleMoE.select_experts` | `example_exact_topk@1.0` | 2.50% | 2.25% | — |
| 2 | P1 | Q2 | prefill | compare first | `ExampleMoE.select_experts` | `example_exact_topk@1.0` | 2.73% | 0.27% | — |
| 3 | P2 | Q2 | decode | kernel needed | `ExampleAttention.project_queries` | `gemm@1.0` | 6.00% | 5.40% | — |
| 4 | P2 | Q1 | prefill | kernel needed | `ExampleAttention.project_queries` | `gemm@1.0` | 2.87% | 0.29% | — |
