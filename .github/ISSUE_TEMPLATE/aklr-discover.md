---
name: AKLR framework opportunities
about: List what AKLR could take over in a retained sample of a workload
title: "[Discover] <model> <framework>, concurrency <n>"
---

/aklr-discover
workload: <model>/<target>/<framework>/<workload>
concurrency: 48
sample: <id of a sample the runner keeps>

<!--
Keep the first line. One field per line, the names as written; replace what is in angle brackets.
`sample: new` asks for a new sample to be taken; it works only where the repository has turned that on. With it,
`again: yes` takes one although the same measurement is kept.
A comment that starts with /aklr-discover asks again, and its fields override those of the issue.
A run is started only for someone who can write to the repository, and only where the repository has turned this on:
harness/automations/shepherd/scripts/discover/README.md
-->
