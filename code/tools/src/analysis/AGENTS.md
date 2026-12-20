---
title: Analysis package instructions
type: agents
status: active
created: 2025-01-01
updated: 2026-10-10
tags:
  - analysis
  - tools
  - agents
semantic_relations:
  - type: documents
    links:
      - "[[code/tools/src/analysis/README|Analysis package]]"
      - "[[code/tools/src/models/active_inference/AGENTS|Active Inference Models]]"
      - "[[code/tools/AGENTS|Cognitive tools instructions]]"
---

# Analysis package instructions

Diagnostics consume validated `cognitive.recordings` objects. Keep the step
convention explicit. A decision at index `t` produces an observation at `t`
and an updated state estimate at `t+1`. Preserve this alignment when adding
metrics, and check against a hand-calculated example.

The report uses only resources shipped in the wheel. Keep labels and names
as text, preserve strict JSON and the original integer seed on download,
and avoid remote scripts, fonts and data requests. Run the report tests
including the browser test on a host with Chrome or Chromium.

To add analysis behaviour, follow the rules in
[[code/tools/AGENTS|Cognitive tools instructions]]: a real implementation, a
regression test in `code/tests/`, a documented import path, and an export from
`cognitive` if it is meant to be public. Reuse
`cognitive.utils.matrix_utils` for entropy, KL divergence, and expected free
energy rather than re-deriving them.
