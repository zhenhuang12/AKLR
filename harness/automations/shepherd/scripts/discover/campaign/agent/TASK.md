# Task: find the framework-level opportunities of this sample that AKLR could take over

Your verdicts come from your own reasoning. The program gives facts only and checks facts only: it neither tells you the answer nor changes your conclusion for you.

## What you are given

| What | Where (filled in at start) | Notes |
|---|---|---|
| Evidence pack | `{PACK}` | facts a program took from the sample, the sources and the AKLR tree, each with its origin. It holds no conclusion on whether anything can be taken over |
| Raw sample | `{TRACES}` | read from here when the evidence pack is not enough |
| Framework and library sources | `{SOURCES}` | **the sources that match the line numbers of the sampled stack frames are authoritative** |
| AKLR tree | `{AKLR}` | contracts, routes and kernels are all looked up here |
| Contract overview | `{CONTRACTS}` | `contracts.md` lists every contract of this tree, one line each saying what it computes; `contracts/` has for each its tensors, attributes, limits on values and measured points |
| Existing skills | `{SKILLS}` | the sections named below |

Read only these. Take no new sample, run no workload, use no card, change no source.

## Method

Follow the existing skills; this only says which sections to use and where you differ.

| Step | Follow | Difference |
|---|---|---|
| 1. Get the hotspots | `skills/diagnose-inference/SKILL.md` sections 3–5: first fix the phase that decides the metric, then split the time of one step by category and locate it at framework functions (the line on the sampled stack, the shape and dtype of every argument, calls per step, duration of one call) | do not run TraceLens; use directly what the evidence pack has, and read the sample for what it lacks |
| 2. Judge waiting | the same skill, sections 4 and 6: the duration of a communication kernel includes waiting, so compare with the same call on the other cards; after proposing a cause, look for evidence that would refute it | — |
| 3. Check whether AKLR has an interface | `playbooks/optimize-inference-e2e.md` step 3, that is step 1 of `skills/add-aklr-plugin/SKILL.md` (without running a workload) | when there is no service log: see whether AKLR routes are on the sampled stack and whose the launched kernels are; then look in `aklr/plugins/` for a contract **by the computation itself** (also under the directories of other models and engines), and read the contract's binding conditions and the route's declining conditions |
| 4. Choose how to attach | the table of section 2 of `skills/add-aklr-plugin/SKILL.md` and the limits below it | — |

Criteria:

- A similar name or a similar shape is no ground. To say a contract takes a call, give the correspondence of the arguments to the contract's parameters; the program really calls AKLR's binding.
- Whose a kernel is cannot be told from its name alone: other libraries may have kernels of the same name. Use at least two independent pieces of evidence (the code in the AKLR tree that forms the name, service logs, the kernels and launch counts before and after on the same stream, call stacks).
- Whether there is a route on the chain is decided only by frames that really appear on the sampled stacks; a route the tree registers but no stack shows does not count.
- An item whose `origin.kind` is `aklr_direct` has no contract and no measurement: write only `aklr_direct` (or `waiting` / `undecided`), never already taken over, takeable, lacking points or new contract; its kernel cannot be treated as a measured kernel, nor as a contract other items could reuse. The launching file and line are in `origin.launched_at`.
- An AKLR hook on the stack does not mean AKLR's kernel ran: it counts as taken over only when the stack at the launch goes through the AKLR dispatcher (frames of `aklr/core/runtime`); with a hook but not through the dispatcher, the call was declined or handed back and the native code ran.
- A route runs the original function only after it has handed the call back, so its own frame is usually not on the launch stack; only the generic hook frames of `aklr/plugins/<framework>/hook.py` remain there. To tell which route it was, see which function the frame right inside the generic hook is, then find in the tree the route that hangs on it.
- To say "the route declined", point to the line of the condition in the source and explain it with the arguments of this call substituted.
- If a binding status in the evidence pack is marked "this value is not in the sample" (`not_in_sample`), the sample did not record that parameter's value: read the route's source or the call site to find which value is really passed and use the status of that value; do not pick the "usable" one.
- Taking over must not change the native numeric formats and precision behavior. What could be wired only by changing the data format or lowering precision does not count as takeable; say why. A contract that rounds in fewer places than native is no such case: the kernel is taken when its measured error on the same inputs is not above the native one's. Write `same` as `false`, name the rounding in `numeric_difference`, and conclude as for any other contract.
- `takeover.params` must bind exactly as written: whichever tensor you write (transposes and reshapes included) and whichever flags you give, the program asks AKLR's binding just that and does not rewrite it for you. For an entry that has `params_do_not_bind` in `checked.json`, correct it following the forms given there until it binds; for `params_incomplete`, name the missing tensors if the call has them.
- If the takeover differs from native at extreme values (for example a different floor constant), say in `why` what differs and which inputs meet it, and add the field `"numeric_difference": "<one or two sentences>"`. Do not write the field when there is no difference.
- A route must not replace an AITER function outright, nor hang on a function that only wraps one AITER call. The program marks every takeable entry with `plugin_rule`; those that do not keep it go on hold.
- Exception: if the AITER version of the sample opens a plugin interface for that function (in the source the function carries `@route(op=…)`, imported from `aiter.plugin`), having AKLR take it by registering a selector in `aklr/plugins/aiter/provider/` is the proper way and no replacement; write that AITER function as `call_site` and which selector to register as `change`. A function inside AITER that builds or launches the kernel is no such call site: follow the stack outward to the function that AITER opens. An interface settles only where to attach; whether the contract takes these dtypes and sizes is still to be shown. This does not apply to a version without the interface: say then that the sampled version has none, not that AITER has to add one, since another version may have it.
- "Declined" and "route missing" are told apart by **whether any route asked the contract you report**: if a route on the stack asks exactly it and some condition did not let the call through, it is `declined`; if the routes on the stack all ask other contracts, or there is no route, it is `route_missing` (you may write it as adding one question to an existing route). Changing a condition of a route that never asks it wires nothing.
- "Asks exactly it" means whether the route's **code would ask** this contract, not whether this time it reached that statement: if the question is in the code and this call's arguments were kept out by an earlier condition, it is `declined`, not `route_missing`.
- When a hotspot has several sizes with different reasons for not being wired, conclude on **the group that takes the most time**: `args`, `takeover` and the reason all describe that group; give every other group one sentence in `why` (its share, why it is not wired).
- `points_missing` means that **this** route already hangs on the function of `call_site` and asks exactly this contract, and only a kernel is lacking. An AKLR hook on an outer function that asks another contract is not this: report it as route missing.
- To judge `fused_elsewhere`, the fused kernel you cite must be one this call can reach; being in the tree does not count. Write it into `fused`: `route` is the route that launches it and the function it hangs on (the stacks of this sample must pass that function); `conditions` is every condition under which the route lets the call through (row counts, shapes, dtypes); the program substitutes this call's arguments and sends the entry back if they do not hold. The contract must have a usable point (measured and passing) for these shapes and dtypes, written into `evidence`. If any one of these cannot be pointed to or does not hold, you cannot judge `fused_elsewhere`: judge route missing, points missing, new contract or undecided as the facts are, and say in `why` why that fused kernel is not reached.
- When the evidence is not enough, write undecided and say what is missing. Undecided is no shame; a wrong guess is.
- To find a contract, **first read `contracts.md` through** and choose by what is computed, not by name or directory. What a contract takes after only a change of view (`view`, adding or removing dimensions of length 1, passing fewer optional tensors) counts as taken too; it counts only as **one call for one call with no data moved**. What fits only after copying data to make it contiguous, or after splitting it into several calls, does not count as taken: conclude as if that contract did not exist, and write the split into `why` for later reference.
- Every required input of a contract needs a tensor in this call that means the same (a view, or adding or removing dimensions of length 1, may give it); if the call has none, a made-up placeholder or another tensor borrowed for it does not make the contract take the call, even if the kernel reads none of it, and neither does a contract with a write the call does not have and that cannot be switched off (rewriting an input the call leaves unchanged, or writing the result a second time).
  One exception: where the contract itself states a value of an input that means "none" (an index of -1, say), the route may make that input with that value, and with it a buffer the contract writes only for the input's other values; neither is a placeholder. It holds only when the call being taken over does not itself do what that value switches off (otherwise the value drops it). An input for which the contract states no such value stays under the rule above. The program cannot ask the binding with a tensor the sample does not have, so leave these out of `params` (the entry is held as `params_incomplete` for a person), and say in `takeover.change` which tensors the route makes, with what value, and on which line the contract states it.
- **Whether a call can be taken and whether it is worth handing out are two things.** The verdict answers only the first: a small gain, a different precision floor, or a takeover that could only replace an AITER function outright changes no verdict and is written under "dispatch" below. Never turn "route missing" into "new contract" because it is not worth it.
- Before reporting `new_contract`, every contract in the evidence pack's `contracts` that takes the sampled arguments (`taken`) must appear in `rejected_contracts` with why it does not count, pointing to the line of the contract or of the kernel source. Leave one out and the entry is sent back. Add the close contracts you found or thought of yourself.
- What is only the framework's own copy, fill or concatenation, with no computation to take over, is reported as `copy_only`, not `new_contract`. The line is whether the value of an element changes: carrying it unchanged to another address or layout (writing into a KV cache, splitting and rearranging included), or into a wider format that always keeps the value, is moving; rounding, truncating, scaling and quantizing are not, even when a copy kernel of the framework launches them.
- One verdict for each kernel. A kernel that moves data and one that computes may be fused together, yet do not put the moving one into the `covers` of a `new_contract`: report `copy_only` on its own and say in its `why` that it can be dropped with the other.

## The only verdicts

| `verdict` | Meaning | Takeable | Required besides the common fields |
|---|---|---|---|
| `taken_over` | AKLR's kernel already runs this call | no | `call_site`, `kernels` |
| `aklr_direct` | AKLR has a kernel but no contract: AKLR's own code launches it directly (the evidence pack's `origin.kind` is `aklr_direct`) | listed apart | `call_site`, `kernels` |
| `declined` | an AKLR route is on the call stack but declined, and native ran | yes (takeover declined) | `call_site`, `args`, `takeover` (with `route` and `change`), `declines`, `after_wiring` |
| `route_missing` | an AKLR contract takes this call and no route is on the stack | yes (route missing) | `call_site`, `args`, `takeover` (with `params` and `change`), `after_wiring` |
| `points_missing` | contract and route exist; rows, sizes or measurements are lacking (what an interface change alone would wire is not this) | yes (kernels to add) | `call_site`, `args`, `takeover` (with `params`, `route`) |
| `new_contract` | no contract takes it and computes the same thing; a new contract and kernel are needed | listed apart | `call_site`, `args`, `rejected_contracts`, and in `missing` where you looked |
| `fused_elsewhere` | this computation is already part of an AKLR fused kernel that this call can reach | no | `call_site`, `args`, `fused` (with `route`, `conditions`) |
| `copy_only` | the framework's own copy, fill or concatenation; no computation | no | `call_site`; also `moves` when the kernel is not one of torch's own copies, or the format changes |
| `waiting` | the time is mainly spent waiting for other cards or for the host | no | `waiting` |
| `undecided` | not enough evidence | no | `missing` |

Common fields (every entry): `id`, `covers`, `verdict`, `share`, `share_of`, `why`, `evidence`.

One item of the evidence pack (`h01`…) is one kernel; when the same kernel is launched from several framework functions (the innermost one in model / layer code), it is split by function into several items (`h04a`, `h04b`…), each with only its own stacks, arguments, contracts and routes, and the share goes to each function by paired launches (the item's `time_basis` says how much was measured by pairing and how much apportioned). Every listed item must have a verdict and appear in the `covers` of exactly one entry. Several items that one takeover at one place solves are written as one entry.

How some fields are meant:

- `share` = the sum of the `share` values in `index.json` of the items covered; `share_of` follows `time.denominator` (it is the total GPU kernel time of that card in the timed window, not wall-clock time).
- The shape and dtype of every tensor in `args` must be found in the `native_args` of the items covered. When several neighboring launches are taken over as one, some input shows only in the launch of the neighboring kernel: add `"item": "<the id of that item in the evidence pack>"` to that tensor; the program looks in that item's `native_args` and checks that its stack also passes the function of `call_site`. That item need not be in `covers`, and its share is not counted.
- `waiting.per_rank_us`: the duration per step of each card (µs), the sum of `time.ranks[].us_per_step` over the items covered. This verdict needs the numbers of at least two cards.

## Takeable entries must fill `after_wiring`

What happens once the interface is attached, one of two:

| Value | Meaning |
|---|---|
| `ready` | the sizes of the sample have measured, passing points in an existing contract; it serves as soon as it is attached |
| `needs_points` | it can be attached, but points, kernels or measurements are lacking; changing the interface alone still runs native |

- Measurement status is read from the contracts with the tree's `measured/schemas` laid over them.
- Writing `ready` requires `takeover.params` as well (for `declined` too); the program asks the binding and the status of the points with it.
- When parameters the sample does not give (attributes and scalars of the contract; the sample has only tensors) decide which point is hit, `ready` requires either that every value of them has a usable point, or that `takeover.params` gives the value really passed and the source line that passes it:

```json
"<parameter name>": {"value": "<value>", "at": 0, "file": "<relative path>"}
```

  `file` defaults to `takeover.route.file`, and to `call_site.file` when there is no route. The program checks that the line really writes this value (a string in quotes or as `torch.<name>`, numbers and booleans as they are); a value without a line does not count.
- Left out, or `ready` where the program finds no passing point, is recorded as `needs_points` with the reason; the entry is not sent back.

## Takeable entries and `points_missing` also state: why not served, cost, risk, dispatch

| Field | What to write |
|---|---|
| `not_served_because` | required for `route_missing` and `points_missing`: why AKLR was not used this time, pointing to a line of source (for example no route hangs on this function, or this version of the library has no plugin interface; or there is a route but no usable kernel for this size, pointing to the line that hands the call back). For `declined` the reason is `declines`; do not repeat it |
| `numerics` | what precision native and AKLR each compute with, written as below |
| `cost` | one or two sentences: how many routes to change, whether kernels or measurements must be added, which sizes to measure |
| `risk` | one or two sentences: where results may not be bit-identical, when it may be slower, what it relies on |
| `dispatch` | when you have a reservation of your own, write `{"to": "hold", "kind": "<what it is about>", "why": "<reason>"}`, with one kind of the table below. Write nothing when you have none |
| `takeover.removes` | only where one call of the kernel also stands for launches that other entries cover: the list of those items, such as the matmul in front that the contract computes as well |

- An entry lacking any of the first four is not handed out.
- What a reservation is about, `kind`, the lightest first. When it touches more than one, write the last of them that applies:

| `kind` | What it says | What becomes of the entry |
|---|---|---|
| `gain` | there is little to gain, or other work is worth more, such as a larger kernel, not written yet, that takes this call in too | handed out, the reservation goes along: the program bounds the gain itself |
| `speed` | AKLR's kernel may be no faster than the native one | the same: a kernel is measured before it serves |
| `accuracy` | whether AKLR's kernel is as exact as the native one is not shown yet | the same: both errors are compared before it serves |
| `plugin_rule` | it replaces an AITER function, or its function only wraps one AITER call | the program reads this itself: held where it finds so, handed out with the reservation where it does not |
| `rule` | the way to attach it breaks another rule: it changes a number format or quantizes, or it only fits after a copy or as several calls | held |
| `unneeded` | the call should not be there: it goes by a change that has nothing to do with AKLR taking it over | held |
| `unknown` | a fact is missing that may change the verdict; name it in `why` | held |

  A reviewer reads the text of the reservation and says for itself what it is about. Only when both say one of the first four is the entry handed out; without a `kind` it is held.
- `takeover.removes` counts toward the gain of the entry. An item that `args` names with `item` counts without being listed only where `args` takes every tensor its launch took, two or more, each with that `item`; otherwise the report names it as not counted. The program takes a listed item only when its launches pass the function of `call_site`, most of the tensors they took are in this entry's `args`, and it is not already served by AKLR, fused elsewhere or waiting; the reviewer checks that the contract computes what the item computes and that nothing else uses its result. The other entry still covers the item: do not move it into `covers`.
- `numerics` is required for every such entry, and you must read the source on both sides yourself, not go by names or memory:

```json
"numerics": {
  "native": {"says": "<types of the intermediate accumulation and partial sums, where it rounds, the floor for tiny values and the exponent cut-off>", "file": "<native source>", "line": 0},
  "aklr": {"says": "<the same items; look at the measured kernel if there is one, otherwise at what the contract and the reference allow>", "file": "<inside the AKLR tree>", "line": 0},
  "same": true
}
```

  `file` / `line` point to the line that shows the intermediate type or the floor, not to the top of the function. If any one item differs (including an intermediate precision the contract allows that is lower than native), write `same` as `false` and say in `numeric_difference` which inputs meet it. A different summation order, fused or unfused multiply-add, or a possibly different last bit do not count as different; write them in `risk`. A comparison the program refuses (a line that does not check out, a `same` that is not `true` or `false`) counts as a numeric difference unless it says `true`.
- The program also puts these entries on hold by itself: replacing an AITER function outright or wrapping only one AITER call, having a `numeric_difference`, arguments that do not bind, `params` that leave out a tensor the contract cannot do without (`params_incomplete`). Nothing you write turns them back into "suggest".
- The program computes the upper bound of the gain from the step time of the sample; you need not estimate it, and do not change a verdict because the gain is small.

## When an argument is not in the evidence pack

`native_args` may be incomplete. When the shape is in a kernel-level event of the raw sample, add an entry to `evidence` that points there:

```json
{"file": "<name of a sample file the evidence pack lists>", "at": "External id 123; correlation 456", "says": "<which argument's shape is here>"}
```

- `file` must be a sample listed in the evidence pack's `index.json`. `at` uses `External id N` or `correlation N`; separate several numbers with commas.
- The event must belong to a launch of the items in `covers` themselves: every launch inside it is theirs; or it directly holds one of their launches (the launches of other kernels sit in deeper events); or it is the `kernel_shapes::` mark of the same name right before that launch. An event of the same shape elsewhere does not count.
- When other items of one call also use some argument, put those items into `covers` as well.

## What the route read at the time, and from which line it returned

When the evidence pack has `evidence/route_attributes.json` and its `recorded` is true, look at it first and only then infer conditions. Use only the groups of this very call: `caller` lies on the call stacks of the items covered, the shapes and dtypes of the tensor arguments are the same, and `window` or `capture` of `calls` is not 0; other groups are other calls and their values cannot be borrowed.

- `returned[].at` is the return line the route actually reached. Write the `if` that decided it as `declines.line`, and the branch actually taken as `declines_when`. When the route asks the contract you report only inside a branch this call did not take, and hands the call back further down at another condition, `declines` is the condition that kept the call from asking that contract; name the line it returned from in `why`.
- Write the values read in `reads[]` into `declines.values`, the keys copied from `source` (for example `"ctx.length": 48`). The program substitutes and checks group by group; it counts only if every group makes the route give up.
- If `returned[].kind` of these groups has `served` or `answered`, the route took the call, and `declined` cannot be written.
- No group for this call, a value marked `missing`, or `truncated` not 0 within the window: write `undecided` as it is, say what is missing, do not guess.

Without this record, or when the values of the condition can be derived from `args`, write as the next two sections say.

## Conditions that use local variables of the function

Add `derived` to `declines`, saying how each variable comes from `args` and which source line assigns it:

```json
"derived": {"<variable name>": {"expr": "x.shape[0]", "line": 0}}
```

`expr` allows only: `.shape[i]`, `.size(i)`, `.ndim`, `.dim()`, `.dtype` of names in `args`, integers, `*` and `//`. `line` is the line of `declines.file`, in the same function as the condition, that assigns this variable. When the condition uses an attribute of an object (such as `ctx.length`), write `"ctx.length": {"expr": "x.shape[0]", "file": "<the file that assigns it>", "line": 0}`: `line` is the line that assigns this attribute, that file must have only this one place that may assign it (`+=`, `setattr` and a default in the class all count), the file must be related to this call (it is the file of the hooked function, or that file refers to the class), the right side must be computable from `args`, and every local variable on the way may be assigned only once (names of `args` are spelled as in that function). The program computes the value, so it need not be written into `values`; when the right side of that source line can be computed from the arguments (shape subscripts, `size`, `numel`, `int()`, integer division, multiplication, unpacking of a shape and earlier assignments are understood), the two must be equal; what cannot be computed is kept with a note.

## A route that reshapes before handing over to the contract

Write that parameter in `takeover.params` as:

```json
"<tensor parameter of the contract>": {"arg": "<name in args>", "view": [0, 0], "at": 0}
```

- `view` is the shape after reshaping; its element count must equal that of the original argument, and the dtype is unchanged.
- When that line first reinterprets the dtype bit for bit and then reshapes, add `"dtype": "<the type it becomes>"`; equality is then checked by total bytes. The line must write that `view(torch.<type>)`, and the same chain of calls must have no numeric conversion.
- `at` is the line number that reshapes, in `takeover.route.file` by default; give `"file"` as well if it is in another file. That line must really reshape with something like `view` / `reshape` / `flatten` / `squeeze` / `unsqueeze` / `rearrange` (a `view` that changes the dtype does not count).
- The program asks the binding with the reshaped shape.

## Output

Write one file only, `{OUT}/answers.json`:

```json
{
  "schema": "aklr-discovery/1",
  "items": [
    {
      "id": "A1",
      "covers": ["<item ids of the evidence pack>"],
      "verdict": "<one of the table above>",
      "share": 0.0,
      "share_of": "<the denominator, as the evidence pack writes it>",
      "why": "<two or three sentences>",
      "call_site": {"file": "<relative path under the source root>", "line": 0, "function": "<function name; a method is Class.method>"},
      "args": [{"name": "<parameter or variable name in that function>", "shape": [0, 0], "dtype": "<such as bfloat16>"}],
      "after_wiring": "<ready or needs_points>",
      "takeover": {
        "contract": "<contract_id>",
        "params": {"<tensor parameter of the contract>": "<name in args>", "<scalar or attribute of the contract>": 0},
        "route": {"file": "<relative path>", "line": 0, "function": "<function name>"},
        "change": "<what to change>",
        "removes": ["<item covered by another entry whose launches this takeover makes unnecessary>"]
      },
      "kernels": ["<names of the kernels this call really launched, as in the sample>"],
      "declines": {
        "file": "<file of the route>",
        "line": 0,
        "source": "<the condition as written on that line, verbatim>",
        "declines_when": true,
        "values": {"<sub-expression of that text>": 0}
      },
      "not_served_because": {"says": "<why AKLR was not used>", "file": "<relative path>", "line": 0},
      "numerics": {
        "native": {"says": "<precision, rounding, floor>", "file": "<relative path>", "line": 0},
        "aklr": {"says": "<precision, rounding, floor>", "file": "<relative path inside the AKLR tree>", "line": 0},
        "same": true
      },
      "cost": "<one or two sentences>",
      "risk": "<one or two sentences>",
      "dispatch": {"to": "hold", "kind": "gain | speed | accuracy | plugin_rule | rule | unneeded | unknown", "why": "<only with a reservation>"},
      "rejected_contracts": {
        "<contract_id>": {"why": "<how what it computes differs>", "file": "<relative path inside the AKLR tree>", "line": 0}
      },
      "fused": {
        "file": "<the fused kernel, relative path inside the AKLR tree>", "line": 0,
        "route": {"file": "<file of the route>", "line": 0, "function": "<function name>", "target": "<the framework function it hangs on, as module.Class.method>"},
        "conditions": [
          {"file": "<file of the condition>", "line": 0, "source": "<the condition, verbatim>", "passes_when": true, "values": {"<sub-expression>": 0}}
        ]
      },
      "waiting": {"per_rank_us": {"0": 0.0, "1": 0.0}},
      "missing": "<which evidence is missing>",
      "evidence": [{"file": "<path in the evidence pack, the sample or the sources>", "at": "<line or event number>", "says": "<what this shows>"}]
    }
  ]
}
```

Leave out the keys that do not apply. `fused.conditions` are written and checked like `declines`; `passes_when` is the value of the condition for which the route lets the call through. `declines.values` may hold only values that can be derived from `args` (shapes, ranks, dtypes), literals written in the source, or values read in `route_attributes.json` (for local variables use `derived` above); `declines_when` is the value of the condition for which the route gives up. Copy `declines.source` from that line; a trailing comma or line continuation and a leading `if` / `and` make no difference.

## What the program checks

| Checked | When it fails |
|---|---|
| the cited source locations exist, and the sources they are in passed the check of stack-frame line numbers | the entry is sent back as `undecided` |
| the line of `call_site` is inside the function it names; for every item covered, the sampled call stacks pass this function | sent back |
| the shapes and dtypes of `args` are in the evidence pack, or in sample events that `evidence` names and that belong to the items' own launches; `share` agrees with the evidence pack | sent back |
| `after_wiring` is `ready`: the binding takes it, and there is a measured, passing point | not sent back; recorded as `needs_points` with the reason |
| `taken_over`: the kernel was launched in this item, is AKLR's, and every launch stack goes through the dispatcher | sent back |
| `declined` / `route_missing` / `points_missing` / `new_contract`: the launch stacks do not go through the dispatcher | sent back |
| `declined`: every item covered has that route on its stack (its own frame, or inside the generic hook the function it hangs on), and it asks exactly this contract; the condition text is on that line of the AKLR tree; with the arguments substituted it really gives up | sent back |
| `route_missing`: AKLR's own binding takes the call; neither `call_site` itself nor anything inside it has a hook that asks this contract (a hook only outside it does not send the entry back; a note is recorded) | sent back |
| `points_missing`: the binding takes it; that route is on the stack, hangs on exactly the function of `call_site` and asks exactly this contract | sent back |
| `new_contract`: every contract the evidence pack says takes it is in `rejected_contracts`, and the cited lines exist | sent back |
| `fused_elsewhere`: the fused kernel is in the AKLR tree; the sampled stacks pass the function the route hangs on; every condition to let through holds with the arguments | sent back |
| `copy_only`: the kernel is one of torch's own copies or fills, the operator that launches it only moves data, and both ends of a copy have the same format or one that always keeps the value; any other kernel needs `moves` | sent back |
| `waiting`: the numbers of the cards agree with the evidence pack | sent back |
| every item of the evidence pack is covered by exactly one entry | the whole answer is reported as incomplete |

`moves` is written `{"file": "<framework source>", "line": 0, "source": "<that line, verbatim>", "says": "<why the values do not change>"}`, pointing to the line that writes the elements out unchanged. The program checks that the line exists and that the tensors read and written have one format; rounding a floating-point value never counts as moving.

Sending back changes only `verdict` and records the reason; everything else you wrote is kept as it is.
