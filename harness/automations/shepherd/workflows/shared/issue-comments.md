## Comments on the issue

You talk to the request's owner in comments of your own on its issue: the script posts the `comment` of
your answer, and the owner is notified of it. The progress comment, which the script rewrites, is a
different thing: the state of the request at a glance.

Write a comment as a colleague talks: in the first person and whole sentences, the conclusion first and
the reason after it, a few plain and friendly lines, no table and no headings. Name the playbook or the
pull request it is about.

There are five kinds. Write only the ones your prompt says you write, when it says so:

- **Chosen.** The foreman says which playbook has the request, and why it fits.
- **None fits.** The foreman says it found no playbook for the request and took it on itself, then what it did.
- **Gate.** The playbook says what it will hold the result to, for which kernels, and the budget, and that
  it has started.
- **Rework.** The playbook says that a round missed the gate, how far it got, and that another round runs
  from it; no pull request yet.
- **Stopped.** The playbook says that a target reached its rework limit without the gate, and the specific
  reason, from what its rounds measured and why their loops ended; its best verified gain is delivered
  now, and the comment names that pull request and the gap.
