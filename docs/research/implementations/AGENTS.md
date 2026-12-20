---
title: Research implementations instructions
type: agents
status: stable
updated: 2026-12-19
---

# AGENTS.md — `docs/research/implementations/`

- This folder holds no implementations. The implemented agents are
  `Things.Simple_POMDP`, `Things.Continuous_Generic` and the homeostatic
  controller in `cognitive.models.active_inference`.
- The two-level controller in `code/tools/src/episodes.py` composes discrete
  dispatchers. Keep it distinct from a hierarchical policy type, which
  `InferenceConfig` rejects. Ant colonies and multi-agent systems are designs.
- Parent rules: [../AGENTS.md](../AGENTS.md).
