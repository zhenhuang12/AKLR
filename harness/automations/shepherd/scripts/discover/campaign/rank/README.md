# From checked questions to a ranked list

Two programs that turn the checked and reviewed questions of one sample into a list a person can act on. They need
Python 3.12 and nothing else: no GPU, no model, no credentials. They change no verdict and write to no service.

| Program | Reads | Writes |
|---|---|---|
| `rank.py` | one phase: the evidence pack and the merged questions | `ranked.json`, `report.md` (fits one GitHub comment), `report_full.md` |
| `overview.py` | the `ranked.json` of every phase | one table over the phases |
| `error_bounds.py` | an AKLR tree | the error bounds of its contracts; `rank.py` calls it when `--bounds` is not given |

## Try it

`example/` has two phases of a made-up load, with made-up numbers. From this directory:

```bash
OUT=$(mktemp -d)
for phase in decode prefill; do
  python3 rank.py --pack example/$phase/pack --merged example/$phase/merged.json \
    --bounds example/bounds.json --about example/about.json --out $OUT/$phase
done
python3 overview.py --out $OUT/overview.md decode=$OUT/decode/ranked.json prefill=$OUT/prefill/ranked.json
diff $OUT/decode/report.md example/expected/decode.md && diff $OUT/overview.md example/expected/overview.md
```

[`example/expected/overview.md`](example/expected/overview.md) and
[`example/expected/decode.md`](example/expected/decode.md) show what comes out.

## What decides the list

| List | A question is there when |
|---|---|
| `reuse` | wiring alone serves it: a measured, passing point exists for these sizes |
| `kernel` | the contract takes the call, a kernel or its measurement is missing |
| `hold` | it is disputed, or the independent review did not confirm it; the report says why |
| `low` | the most it could gain is under 0.1% of the step |

- **The gain is an upper bound.** It is the question's share of the step times (1 - launch floor / median launch). It
  knows nothing of memory bandwidth, so it is far too high for a kernel that already runs at the memory's speed.
- **Accuracy is decided by the contract's bounds, not by what an answer says.** Most contracts are held to a float32
  reference, which allows more error than the native kernel may have. By default (`--accuracy condition`) a new kernel
  for such a contract carries the condition that its measured error is not above the native kernel's on the same
  inputs, and a kernel that exists is held until the two were compared. `--accuracy hold` holds both.
- **Two phases share one order only when the pack says how much of a request each phase is.**

## Input

- `pack/time.json`: `step_us_median`, or `step_us_baseline` with `"step_from": "baseline"`; `launch_floor_us`; and per
  item `us_per_step`, `one_launch_us_median` and optionally `off_critical_path`. `request.phase_fraction` is optional.
- `pack/items/<id>.json`: the item's sampled `stacks`, each a list of `frames` from the inside out.
- `pack/index.json`: `inputs.tree.path`, the AKLR tree. Only read without `--bounds`.
- `merged.json`: `questions`, each with `verdict`, `covers`, `share`, `originals` and `review`. The files in `example/`
  hold every field that is read.
- `--bounds`: `{contract: [bounds that allow an error]}`; an empty list says the contract is exact, and a contract
  that is not in the file counts as one that allows an error.

What an agent or a trace wrote is put in the report as one line, without HTML, images or mentions.

## Before dispatch

This is a planning report. A zero tolerance in a contract can still be paired with a custom
comparison, such as comparing IDs in any order. Treat every reuse row as a candidate. Verify
the native and candidate errors on the same inputs for every output and input modified in place
before dispatching it. A high rank cannot supply that evidence.

Use `--bounds` for portable examples and for packs from other people. Without this argument the
helper imports Python code from the AKLR checkout named in the evidence pack. Use that mode only
with a trusted pack and a trusted local checkout.
