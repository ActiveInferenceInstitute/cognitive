---
title: Scaling limits of the discrete agent
type: research
status: stable
updated: 2026-12-19
semantic_relations:
  - type: relates
    links:
      - "[[docs/api/api_reference]]"
      - "[[knowledge_base/mathematics/policy_selection]]"
---

# Scaling limits of the discrete agent

With `A` available actions and a horizon of `H` steps, there are `A ** H`
action sequences of length `H`. The dispatcher scores sequences in
lexicographic order up to `InferenceConfig.policy_limit` (default 4096).
`DiscreteGenerativeModel.enumerate_policies(horizon, limit=None)` returns
the full list when no limit is given.

The dispatcher raises `ValueError` if its limit excludes all sequences
starting with any one action. A limit that covers every first action can
still omit continuations. For two actions and a horizon of two, a limit of
three includes `00`, `01` and `10` while omitting `11`. Use the full count
when comparing all continuations.

With `method="sampling"`, the [dispatcher](../../../code/tools/src/models/active_inference/dispatcher.py)
samples first actions after scoring the enumerated sequences. In the
[[hierarchical|two-level corridor episode]], each dispatcher enumerates its
own sequences.

`cognitive-benchmark` times a 64 by 64 softmax, one dispatcher belief update,
one `SimplePOMDP` step and one continuous step. It does not measure policy
enumeration. See [the benchmark implementation](../../../code/tools/src/benchmarks.py).
