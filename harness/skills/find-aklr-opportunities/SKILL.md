---
name: find-aklr-opportunities
description: Sort the hotspots of a diagnosed inference workload by what AKLR can do about each - reuse a qualified kernel, measure one, write one, add a contract, or nothing yet - with the evidence for each answer and what is still open. Use when given a hotspots.json of diagnose-inference and asked what is worth doing in AKLR, why AKLR does not serve a hotspot, or which hotspots kernel or plugin work can start from. It does not capture traces, run the workload or change code.
---

# Find AKLR opportunities

Input: `hotspots.json` of [`diagnose-inference`](../diagnose-inference/SKILL.md), and the checkout that the workload was
served from.

Result: a list of what to start, what is held and why, what the evidence does not settle, and what AKLR serves already.

A wrong start costs GPU days, an open question one more look. Where the evidence does not settle it, the answer is `unknown`.

## 1. Read what is known without you

```bash
script=harness/automations/shepherd/scripts/inference/opportunities.py
python3 $script report hotspots.json --checkout <served checkout>
```

It needs no torch, no GPU and nothing filled in. For each hotspot it says what became of the call:

| Outcome | What the stack shows | Next |
|---|---|---|
| `served` | a call of AKLR's runnable | Nothing. A faster kernel is kernel work on its schema |
| `dispatched without a kernel` | AKLR's dispatcher, and no runnable below it | Which reason it gave: `AKLR_TRACE=all`, or the call against the contract's files |
| `handed back` | a hook or a route of AKLR, and native code below it | The line of the route that hands it back |
| `no frame of AKLR` | neither | Whether an op computes this, also under another model or engine |
| `not shown` | the evidence has a gap, which the report names | Close the gap. Until then the answer is `unknown` |

Use the checkout that served the workload; of a Shepherd branch the script reads `measured/` as the server does. Lines move
between versions, and so do contracts and measurements: a stack that does not fit the checkout settles nothing.

## 2. Settle the rest

`python3 $script draft hotspots.json --checkout <served checkout> > opportunities.json` writes the file to fill in. Give
`versions` as the workload had them (`aklr` with its commit, `aiter` as its version number, and each package that the
kernel's `requires` names), and for each open hotspot an `answer` with `why`:

| `answer` | When | Give |
|---|---|---|
| `reuse` | A qualified kernel has the call's Point | `contract`, `schema`, `call`, `seen_in`, `numerics`, `errors` |
| `measure` | The kernel of the Point has no measurement | the same without `errors` |
| `kernel` | A contract admits the call, and no qualified kernel has its Point | the same without `schema` and `errors`, and `accepts`: how the contract's ranges and conditions admit it |
| `contract` | No contract computes this | `looked_at`: the nearest contracts, with those on the stack and of its routes, each with why it is another; `numerics` |
| `waiting` | The time is a wait | `waits_for`: what for, and what shows it |
| `unknown` | Anything else | `missing`: the evidence that would settle it |

- **`call` is the whole Point:** every axis, every attr, the dtype of every tensor (`null` for one that is not passed) and
  the layout, as the call has them and in the words of the contract's files. Files of one contract with equal sizes can
  differ in the rest: `unified_attention@1.0` has the same sizes with a window and without one, and only one of the two
  kernels qualifies. `seen_in` says for `axes`, `attrs`, `dtypes` and `layout` where each value was seen that the hotspot
  does not show. A schema is not such a place.
- **`declined_by`:** for a call that was handed back or dispatched, `file`, `line` and `source` (the whole line) of AKLR's
  line that declines it. Check its condition against this call, not against the function in general. The line shows where a
  call can be handed back, not that this one was: `trace` is the line that a run with `AKLR_TRACE=all` logged for it,
  `[aklr op] ...` or `[aklr plugin] ...` with `result=fallback`. Without it the answer is held. Its reason has to go with
  the answer: of an op, `not_warmed` with `reuse`, `not_measured` with `measure`, one of `no_schema`, `no_workload`,
  `not_qualified` and `inaccurate` with `kernel`, `no_schema` or `out_of_contract` with `contract`; of the plugin also
  `out_of_contract` with each. A line of the plugin, and one with `point=-`, names no sizes, and the log has each distinct
  call once: see that it is this call's.
- **`numerics`:** `native` names the format in which the native side sums and those it rounds to, `aklr` the same of the
  contract's reference or kernel, with the lines read. Different formats are held: a person accepts them or not.
- **`errors`:** AKLR's validation holds a kernel to the error bounds of its contract, against a reference. It never compares
  with the native kernel, so a kernel that passes can still be less exact than what it replaces, and `determinism` only
  says that two runs give the same bytes. For a kernel that exists give the error of both on the same inputs: `inputs`
  (seed and distribution), `source`, and `native` and `aklr` under `max_abs` and under one of `mean_abs`, `rmse` and
  `relative_l2`, since a kernel can be better in one and worse in the other. Each gives a number for each output by its
  name, and for each input that the kernel writes in place (`mutable` in contract.py), or one number where there is only
  one. `max_ulp` and `mismatches` may be added; all of them grow with the error, and the kernel is held when it is above
  the native one in any. An SQNR of d dB is a `relative_l2` of 10 ** (-d / 20). A `reuse` without them is held. A `measure` or `kernel` may start, on the condition in the report: the
  kernel's error on the same inputs is not above the native one's. No contract is exempt: its bounds do not tell how its
  reference compares.
- **`attach`:** when the function only wraps one AITER call, what else it does. A route does not replace such a function:
  see step 2 of [`add-aklr-plugin`](../add-aklr-plugin/SKILL.md).

```json
{
  "hotspot": "attention",
  "answer": "reuse",
  "why": "the route passes the window on, and the contract has it as an attr",
  "contract": "unified_attention@1.0",
  "schema": "aklr/plugins/aiter/provider/attention/impls/triton/<name>/<hash>.json",
  "call": {
    "axes": {"batch": 3, "total_q": 24, "...": 0},
    "attrs": {"window_size": [-1, -1], "causal": true, "...": false},
    "dtypes": {"q": "bfloat16", "...": null},
    "layout": "kv_split_pages"
  },
  "seen_in": {
    "axes": "head_dim: the model's config.json",
    "attrs": "window_size, causal: <engine file>:<line>, the call's arguments",
    "dtypes": "cu_seqlens_q: <engine file>:<line>",
    "layout": "<engine file>:<line>, the cache's allocation"
  },
  "declined_by": {
    "file": "aklr/plugins/...", "line": 88, "source": "if window != (-1, -1):",
    "trace": "[aklr plugin] pid=7 framework=vllm target=<the hooked function> route=<name> result=fallback reason=out_of_contract"
  },
  "numerics": {"native": "sums in float32, rounds to bfloat16 (<file>:<line>)", "aklr": "sums in float32, rounds to bfloat16 (<file>:<line>)"},
  "errors": {
    "max_abs": {"native": 0.031, "aklr": 0.03}, "relative_l2": {"native": 0.0012, "aklr": 0.0011},
    "inputs": "seed 0, ...", "source": "..."
  }
}
```

## 3. Check and report

```bash
python3 $script check hotspots.json opportunities.json --checkout <served checkout>
python3 $script report hotspots.json opportunities.json --checkout <served checkout>
```

`check` ends with 1 and names each answer that the evidence contradicts or does not carry. Correct the answer, not the
evidence. The report puts an answer under "Ready to start" only when nothing holds it: a diagnosis that is not
complete, a hypothesis, another version, an unmet requirement of the kernel, a larger error than the native kernel's or
none compared, a cited line without AKLR's log, a missing place to attach.

The program sees neither whether a contract computes what the call computes nor an input that the call passes and no answer
mentions, and it takes your word for the precision and for what was seen where. Have someone who did not write the answers
read the cited lines of everything that is ready before work starts.
