# Route record probe

Records, in the profiled server only, what the conditions of AKLR's routes and selectors read each time they are
asked, and what each call gave back. The probes are `sys.monitoring` events (Python 3.12+): nothing is wrapped or
replaced, and no property or method is run to read a value.

## Mounting

From the repository root, configure the environment of the **profiled** server only.

```bash
export PS_ROUTE_ATTRS_DIR="$(mktemp -d)/route_attrs"
export PYTHONPATH="$PWD/benchmarks/workload/route_probe${PYTHONPATH:+:$PYTHONPATH}"
# Launch the profiled server in this environment.
```

`sitecustomize.py` then loads `ps_route_attrs.py` in every Python process of the server and runs the next
`sitecustomize.py` on the path, if there is one. Each process that asks a route writes `route_attrs.<pid>.json`
into the output directory (schema `aklr-route-attributes/1`). A probe that cannot start says so on stderr and the
server runs without it.

## When it records

Recording is on only while a profiler with Python stacks or a CUDA graph capture is open, and for the first 2000
route calls of a process before any window. A window that only times (no Python stacks) does not log calls.
Monitoring may still have overhead. Measure the baseline in a separate process without the probe.

Keep records local until reviewed. A record can contain tensor metadata, source locations, route conditions
and scalar values from the workload. The probe writes files locally and does not upload them.

The layout of the record and the meaning of each field are in the docstring of `ps_route_attrs.py`.
