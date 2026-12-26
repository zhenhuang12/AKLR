# Checking an agent's answers about a sample

An agent reads an evidence pack and says, for every item of it, whether AKLR could take the framework's call over
(`../agent/TASK.md` is its task). The programs here give the facts and check the facts its answers rest on. They never
say what an answer should be: a claim that cannot be verified turns the entry into `undecided`, with the reason.
Nothing needs a GPU or a model. They need Python with torch, and the dependencies of AKLR.

| Program | What it does |
|---|---|
| `contracts_index.py --tree <AKLR> --out <new dir>` | lists every contract of the tree for the agent to read |
| `check.py --pack <evidence> --tree <AKLR> --answers answers.json --out checked.json` | checks the answers |
| `merge.py --pack <evidence> --tree <AKLR> --out <new dir> g1/answers.json g2/answers.json` | joins the answers of several groups into one frozen question list |
| `confirm.py --pack <evidence> --tree <AKLR> --merged merged.json --out reviewed.json review.json` | puts an independent review beside the questions |
| `discriminate.py --aklr <AKLR> ...` | tells whether a function of a dependency can be taken over |
| `../agent/make_schema.py [--check]` | writes `../agent/answers.schema.json` from the checker's own names |

## The evidence pack is not trusted

An evidence pack may come from anyone.

- AKLR is imported only from the tree given with `--tree`, which you must trust. A tree path the pack records is never
  used. Without `--tree` the program stops with a non-zero exit code.
- When the commit the pack records is not the commit of `--tree`, a warning is printed, and both are written to the
  result.
- Ids of the pack that become part of a path may not hold a separator or `..`.
- The pack does name the directories of the framework sources, which are read and parsed, never imported. A result
  quotes lines of them: read a stranger's pack before you send results back to its author.

## Precision

That a contract allows no error does not mean its output equals the native one bit for bit. Nothing here releases a
kernel because of a contract's error bounds.

## Tests

```bash
# No torch: pytest and pyyaml are enough. The Shepherd tests workflow runs these.
python -m pytest harness/tests/shepherd/test_discover_check*.py
# The cases that bind a call: torch and the dependencies of AKLR, no card. The same workflow, in a job with CPU torch.
python -m pytest harness/automations/shepherd/scripts/discover/campaign/check
```

The data is made up, and both sets build it with `harness/tests/shepherd/discover_check_world.py`. AKLR is read from
the repository the tests are in, or from `AKLR_TREE`.
