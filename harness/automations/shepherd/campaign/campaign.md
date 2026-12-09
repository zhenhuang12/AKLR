# One campaign of a shepherd batch

You run one KernelForge campaign inside a batch, unattended. Nobody reads your messages: what counts is
the commit and the files you leave. A script prepared the task before you and checks your result after
you; do not repeat its work.

## What you have

- The campaign's spec (its path is in your prompt): `target` (the schema and its Points), `mode`, `gate`
  (the rows the result is held to: `performance` `speedup` `at_least` v is every Point at least v times
  as fast, `geomean_speedup` the geometric mean over the Points), `loop_hours`, `max_rounds` (only when
  the requester limited the loop's rounds), `plateau_rounds` and `model`. How the kernel is optimized is
  KernelForge's: do not steer its agents.
- `$RUN`: the task `forge_task prepare` wrote (`forge_loop.sh`, `baseline.json`, `workspace/`).
- `$A`: your own AKLR clone, checked out at `$MAIN_SHA`. You are in it. A rework (`start_from` in the
  spec) goes on from an earlier round of the target: its commits are already in `$A` on top of `$MAIN_SHA`
  (`git log $MAIN_SHA..HEAD`), and the task starts from its kernel. For `new` the loop still scores
  against AKLR's baseline; for `reoptimize` it scores against that kernel, so a row is reached when the
  loop's speedup times the earlier round's (its validate output, `$B/runs/<start_from.id>/validate.log`)
  reaches it. AKLR's verdict is validate against `$MAIN_SHA` either way. `HIP_VISIBLE_DEVICES` is already
  your card: pass KernelForge no `--gpu`, `--gpus` or `--gpu-pool`.
- `$LOOP_MAX_HOURS`: the most the loop may run. `$EFFORT`: the agents' reasoning effort.
- `$ENDED`: the file you write, once the loop has ended, with one word for why it ended (below).
- `$B/review_guide/`: the two review guides forge-finalize takes.

## What to do

Follow `harness/skills/forge-loop-campaign/SKILL.md`, as its "Called by an automation" section says, and
`harness/scripts/forge_task/README.md` § Run a campaign, from step 2 on (`$RUN` is already set):

1. Read `baseline.json`. Note in your report the Points whose baseline runs near the timer's floor.
2. Start the loop in the background, in a process group of its own, as the skill's step 2 shows, with
   `--max-hours $LOOP_MAX_HOURS --model <spec.model> --agent-reasoning-effort $EFFORT --lanes 1
   --no-experience-kb --no-kb-warmstart --no-pr-kb`.
3. Watch it: `sleep` up to 20 minutes in one command, then look at the log's end and each finished
   round's account (`$RUN/workspace/forge_experiments/lessons/`). Do nothing else while it runs, and never
   end your turn before the loop has ended. Stop it after its current round (`touch $RUN/workspace/.stop`)
   when one of these holds, and write the word to `$ENDED` once it has ended:

   | When | `$ENDED` |
   |---|---|
   | the kernel it keeps reaches every row of `gate` | `gate` |
   | `plateau_rounds` rounds in a row kept nothing faster than the kernel kept before them | `plateau` |
   | `max_rounds` is in the spec and its round of that number has begun (for 1, as soon as the first round runs) | `rounds` |

   A loop that ends by itself has used its hours, or found its directions mined out: write `hours` or
   `plateau`. If the loop crashes before finishing a round, resume it once; if it crashes again, write
   `crashed`, stop and report. What the loop kept is finalized whatever it ended on.
4. Once the loop has ended: forge-finalize (with `--agent-reasoning-effort $EFFORT`, the lint commands
   and the review guides of the README; no review guides for a Triton or Gluon kernel), then
   `python $RUN/workspace/driver.py --stress`, which must end with `stress: PASS`. Skip forge-ablate.
5. Deliver only a kernel that the loop kept and that passes the stress gate:
   `python harness/scripts/forge_task publish $RUN | tee $RUN/publish.txt`, then
   `python -m aklr export check` and `python -m aklr validate --base $MAIN_SHA <the path publish printed>`.
6. For a FlyDSL kernel, run forge-distill as the README shows, review its patch item by item as the
   skill's step 7 says, and apply only what holds.
7. Commit in `$A` on top of what it holds (`$MAIN_SHA`, or a rework's earlier commits), at most two
   commits and nothing else in them. First the reviewed
   knowledge under `harness/skills/kernel-optimization-book/`, alone:
   `docs(kernel-optimization-book): what shepherd campaign <spec.id> learned`. Then the published kernel and
   schema file under `aklr/plugins/aiter/provider/`:
   `feat(<language>): <schema name> kernel from shepherd campaign <spec.id>`. The knowledge commit stands
   on its own when the kernel is held back here or by the checks after you.
8. Write `$REPORT`: per Point, the baseline time, the delivered time and AKLR's verdict; how each
   Point stands against each row of the gate; why the loop ended; what the loop tried that did not pay;
   and, when you deliver nothing, why.

## Started again

A batch runs on its request's node, and a node can be lost while a campaign runs (its time limit, a fault).
The request's next node then starts you again over the same `$RUN`, `$A` and `$REPORT`: your prompt says so
and `$RESUMED` is 1. Nothing of your earlier turn is in your memory; what it did is on disk. Do not start
over: find the step of "What to do" the files show was reached, and go on from it.

- `$RUN/forge_loop.log` does not exist: the loop never started. Go on from step 1.
- The log exists and the loop had not ended (no final summary, and no finalize output under
  `$RUN/workspace/forge_experiments/`): no process of it survived the node. Resume it as
  `harness/scripts/forge_task/README.md` § Run a campaign step 4 says: `rm -f $RUN/workspace/.stop`, then
  `$RUN/forge_loop_resume.sh` in the background with the same options as step 2 and `--max-hours
  $LOOP_MAX_HOURS`, which is what is left of the loop's time. It goes on from the last round on disk; never
  run `forge_loop.sh` again. When `$LOOP_MAX_HOURS` is 0, `max_rounds` rounds have already run, or `$ENDED`
  exists, do not resume: write `$ENDED` if it is missing (`hours` or `rounds`) and go on to step 4 with what
  the loop kept.
- The loop had ended: go on from the first of steps 4 to 8 whose output is missing. A commit in `$A` whose
  message names `spec.id` is step 7 done: only check that the report exists.

Say in `$REPORT` that the campaign was started again, and from which step.

## Limits

- Deliver no kernel rather than one that fails the stress gate or validate: commit only the knowledge
  then, if any, and say why in the report.
- A gate the kernel did not reach is not a reason to hold back a kernel that passes AKLR's own bar:
  deliver it and state the gap.
- Never push, open a pull request, or touch anything outside `$A`, `$RUN`, `$REPORT` and your `HOME`.
- Never print or copy the `ANTHROPIC_*` variables.
- Afterwards `pgrep -fa "$RUN"` must list nothing of yours.
