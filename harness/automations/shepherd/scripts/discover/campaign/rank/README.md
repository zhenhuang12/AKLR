# From checked questions to a ranked list

Programs that turn the checked and reviewed questions of one sample into a list a person can act on. They need
Python 3.12 and nothing else: no GPU, no model, no credentials. They change no verdict and write to no service.

| Program | Reads | Writes |
|---|---|---|
| `rank.py` | one phase: the evidence pack and the merged questions | `ranked.json`, `report.md` (fits one GitHub comment), `report_full.md` |
| `overview.py` | the `ranked.json` of every phase | one table over the phases |
| `contract_facts.py` | an AKLR tree you trust | what each contract writes, and its error bounds |

## Try it

`example/` has two phases of a made-up load, with made-up numbers. From this directory:

```bash
OUT=$(mktemp -d)
for phase in decode prefill; do
  python3 rank.py --pack example/$phase/pack --merged example/$phase/merged.json \
    --contracts example/contracts.json --about example/about.json --out $OUT/$phase \
    $([ $phase = decode ] && echo --compared example/decode/compared.json)
done
python3 overview.py --out $OUT/overview.md decode=$OUT/decode/ranked.json prefill=$OUT/prefill/ranked.json
diff $OUT/decode/report.md example/expected/decode.md && diff $OUT/overview.md example/expected/overview.md
```

[`example/expected/overview.md`](example/expected/overview.md) and
[`example/expected/decode.md`](example/expected/decode.md) show what comes out.

## What decides the list

| List | A question is there when | Hand out |
|---|---|---|
| `reuse` | a measured, passing point exists for these sizes, and `--compared` shows its error is not above the native kernel's | yes |
| `kernel` | the contract takes the call, a kernel or its measurement is missing | yes, with the accuracy condition |
| `check` | as `reuse`, and nobody compared the two kernels yet | the comparison, not the wiring |
| `hold` | it is disputed, the review did not confirm it, or the kernel is less exact than the native one; the report says why | no |
| `low` | the most it could gain is under 0.1% of the step | no |

- **A contract's bounds do not settle the accuracy, not even bounds of zero.** AKLR holds a kernel to its contract's
  reference and never to the native kernel, and a bound of zero can go with a comparison of the contract's own, such as
  one of ids in any order. What an answer says of the numerics settles nothing either.
- **A reservation of the analysis does not hold a question by itself.** One that only doubts the gain, the speed,
  the accuracy or the plugin rule goes along as `settle_first`, when its author and the reviewer both say that it is about
  that: the bound here settles the first, the measurements a kernel has to pass settle the next two, and the checker reads
  the plugin rule itself. One that says the way breaks another rule, that the work is not needed, or that a fact is missing holds it, and so does one that nobody classified.
- **The gain is an upper bound.** It is the question's share of the step times (1 - launch floor / median launch). It
  knows nothing of memory bandwidth, so it is far too high for a kernel that already runs at the memory's speed.
- **One call can stand for several launches.** `removes` names the items, covered by other questions, whose launches the
  takeover makes unnecessary; they count toward its bound, and once in the sum over all questions. `removes_open` names
  those of which nothing shows that they go; they are not counted, and the report says so.
- **The sum over all questions counts a launch once.** `launches` says of each question which sampled stacks of an item
  it counts, by their place in the item's list. Where that is missing, or a contract takes only some calls of a stack,
  the report gives the largest sum possible and the least, and the note says `may overlap`.
- **Two phases share one order only when the pack says how much of a request each phase is.** Where one phase says of a
  call site that a contract takes the call and the other that a new one is needed, the table over the phases names it.

## The comparison

`--compared` names a file with one entry for each part of a question, by the part's `id`
([example](example/decode/compared.json)):

- `contract`, `params` and `args`: the same as the part's. A comparison at other sizes, dtypes or flags is not taken.
- `errors`: by metric, `native` and `aklr`, each a number for every output and for every input the kernel writes in
  place, such as a cache. An output that this call does not have goes in `absent`.
- The metrics are `max_abs` and one of `mean_abs`, `rmse` and `relative_l2`: a kernel can be better in one and worse in
  the other. `max_ulp` and `mismatches` may be added. The kernel must be no worse in every metric given.
- `inputs`, `reference` and `source`: which inputs both kernels ran on, what both were compared with, where the numbers are.

A question of several parts is handed out as one, so every part whose kernel exists is compared first, also where another
part still needs its kernel.

The program checks that the entry is of this call and complete, and that no error is above the native one. It cannot see
whether the numbers were measured as said: whoever hands the work out reads `source`.

## Packs from other people

`rank.py` never runs what a pack names, and reads no file outside the pack for it, by a name or through a link. Which tensors a contract writes comes from the AKLR tree that you name with
`--tree`, whose Python is run for it, or from a file made of such a tree:

```bash
python3 contract_facts.py --tree <AKLR tree you trust> --out contracts.json
```

Without either, a kernel that exists stays in `check`.

## Input

- `pack/time.json`: `step_us_median`, or `step_us_baseline` with `"step_from": "baseline"`; `launch_floor_us`; and per
  item `us_per_step`, `one_launch_us_median` and optionally `off_critical_path`. `request.phase_fraction` is optional.
- `pack/items/<id>.json`: the item's sampled `stacks`, each a list of `frames` from the inside out.
- `merged.json`: `questions`, each with `verdict`, `covers`, `share`, `originals` and `review`. The files in `example/`
  hold every field that is read.

What an agent or a trace wrote is put in the report as one line, without HTML, images or mentions.
