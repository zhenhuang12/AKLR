# Check a profile before looking for framework opportunities

From the repository root, point the command at a steady-state trace with Python stacks, shapes and
types. Supply graph captures from the same run when the trace contains graph replays. Omit
`--captures` for eager execution. The checker needs only Python 3.12 and the standard library.

```bash
evidence=harness/automations/shepherd/scripts/discover/evidence
python3 -I "$evidence/coverage.py" decode-TP-0.trace.json.gz --captures captures/ --json coverage.json
```

Read `traces[].share` as the fraction of counted native kernel time for which argument shapes and
types can be found. A Python frame in the AKLR runtime is a proxy for dispatch. The vLLM hook
wrapper alone does not count. The check does not establish the reason for a fallback, the identity
of every argument or the speedup of a proposed patch. Check these separately before assigning work.

| Exit | What to do |
| --- | --- |
| 0 | Every trace has Python stack evidence and reaches at least 95% coverage. Inspect individual hotspots next. |
| 2 | Check the command, step annotations, launch correlations and stack collection. There may be no native time to count. |
| 3 | Inspect `lacking_share_of_native` and `graphs.unmatched`. Collect missing shapes or the corresponding graph captures. |

The threshold uses the unrounded share. For example, 94,999 readable microseconds out of 100,000
fall short. One stream, identical names, order and count are required to match a replay by position.
This also handles a repeated kernel name with different shapes. A match indicates that arguments
were recorded, even if more than one matching capture could supply different values.

Use `--ratios` to omit names from stdout. The optional JSON still contains filenames and kernel names.
Use `--all-steps` for debugging traces without recognized step annotations. That includes warmup.

Run the synthetic checks without GPU hardware, model access or a live service.

```bash
python3 -m pytest -q harness/tests/shepherd/test_profile_coverage.py \
  harness/automations/shepherd/scripts/discover/evidence/tests/test_graphs.py
```
