## Kernel Optimization

**Status:** Running. All 9 campaigns have pods. · **Workload:** Ergo, vLLM, TP8 · **Platform:** MI355X (gfx950)

**Goal** (baseline [`ebf8581`](https://github.com/AMD-AGI/AKLR/commit/ebf858195934cbcf16097d07ade0ff998c81f322)): each GEMM file must reach a geomean of at least 1.1x over aiter. Each RMSNorm file must reach a geomean of at least 1.05x over its starting Triton kernel. Every Point of a delivered file must pass `validate`.
**Limits:** one campaign per file, 1 GPU each, `loop_hours` 4 per loop. There is no deadline and no GPU-minute budget.

### Highlights

- Goals met: 0/9 · eligible: 0 · PRs: 0
- Pending 0 · Assigned 9 (Running 9, Preparing 0) · Completed 0 · Stopped 0 · Blocked 0
- 9 GPUs are in use in `crusoe-hyperloom-dev`, on 9 live pods. All pods were allocated between 15:25 and 15:27 UTC. 49 GPU-minutes used so far. No results yet.

<details open>
<summary>Campaigns</summary>

| Kernel | Status | Speedup | PR |
| --- | --- | --- | --- |
| [gemm\_n1280\_k8192 (54 Points)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k8192/8dda2808eedc8b18.json) | Assigned · Running | — | — |
| [gemm\_n1024\_k8192 (61)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k8192/6b87da9de76b4204.json) | Assigned · Running | — | — |
| [gemm\_n8192\_k2048 (52)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k2048/7b50865c1fe6a816.json) | Assigned · Running | — | — |
| [gemm\_n8192\_k40960 (59)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k40960/0e933cca9f20ad3d.json) | Assigned · Running | — | — |
| [gemm\_n8192\_k1024 (46)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k1024/680a4074c09bff99.json) | Assigned · Running | — | — |
| [gemm\_n4096\_k8192 (96)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n4096_k8192/347eb4e24ada57e2.json) | Assigned · Running | — | — |
| [gemm\_n8192\_k4096 (57)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k4096/1d7e36553a0d69a7.json) | Assigned · Running | — | — |
| [rmsnorm\_hidden\_size8192 (52)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/rms_norm/impls/triton/rmsnorm_hidden_size8192/fb29750be6b7c4c7.json) | Assigned · Running | — | — |
| [rmsnorm\_with\_add\_hidden\_size8192 (52)](https://github.com/AMD-AGI/AKLR/blob/ebf858195934cbcf16097d07ade0ff998c81f322/aklr/plugins/aiter/provider/rms_norm/impls/triton/rmsnorm_with_add_hidden_size8192/94d10e3ec598c765.json) | Assigned · Running | — | — |

</details>

<details open>
<summary>GPU resources</summary>

| Kernel | GPU | Status |
| --- | --- | --- |
| gemm\_n1280\_k8192 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087563307-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087563307/attempts/1) |
| gemm\_n1024\_k8192 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087586099-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087586099/attempts/1) |
| gemm\_n8192\_k2048 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087611345-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087611345/attempts/1) |
| gemm\_n8192\_k40960 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087634319-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087634319/attempts/1) |
| gemm\_n8192\_k1024 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087659285-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087659285/attempts/1) |
| gemm\_n4096\_k8192 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087684520-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087684520/attempts/1) |
| gemm\_n8192\_k4096 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087706959-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087706959/attempts/1) |
| rmsnorm\_hidden\_size8192 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087729652-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087729652/attempts/1) |
| rmsnorm\_with\_add\_hidden\_size8192 | 1 | Running · [Pod](https://global.primus-safe.amd.com/training/detail?id=shepherd-1437773395-50087753576-1) · [Actions](https://github.com/AMD-AGI/AKLR/actions/runs/50087753576/attempts/1) |

</details>

### What's next

Each campaign runs its 4-hour loop. The next update comes when a campaign returns validated results or a run ends.

**Snapshot:** 2026-12-17 15:31 UTC · [Shepherd run](https://github.com/AMD-AGI/AKLR/actions/runs/50085718533)
