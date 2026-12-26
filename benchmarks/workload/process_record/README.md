# Process record

What each process of the served engine says of itself: the switches that decide who serves a call, the engine, AITER and
AKLR it imported (file, version, commit), and whether AKLR is a provider of AITER's plugin interface. The evidence
packer's gate holds the sample's switches against this: without it (or the run's own dependency record) a sample taken
with `AKLR_AITER_PLUGIN=1` is refused, since a server's log says nothing of it.

`python3 -m workload profile ... --keep-sources` mounts it. By hand:

```bash
export PYTHONPATH=<repo>/benchmarks/workload/process_record${PYTHONPATH:+:$PYTHONPATH}
export PS_PROCESS_RECORD_DIR=<capture>/processes
```

`sitecustomize.py` then loads `ps_process_record.py` in every Python process of the server and runs the next
`sitecustomize.py` on the path, if there is one. A process that has loaded AKLR or AITER writes `process.<pid>.json`
(schema `aklr-server-process/1`), again when what it says changes, and at exit.

A background thread checks loaded modules every two seconds without wrapping calls. In one single-GPU SGLang
comparison at concurrency 48, total throughput was 26,043 tok/s without process recording and 25,894 tok/s with
it enabled, a 0.6% decrease. Each run completed 480 requests. With one run per configuration, we could not
estimate run-to-run variation. This comparison does not measure the route probe. Keep process recording off
when measuring the baseline.

Of the environment, it records only
`AKLR_AITER_PLUGIN`, `AKLR_SGLANG_PLUGIN`, `AKLR_VLLM_PLUGIN`, `AKLR_DISABLE` and `AITER_PLUGINS`, and nothing of the
command line. The file paths are those of the server's machine.
