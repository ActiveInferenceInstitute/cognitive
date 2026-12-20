---
title: Hierarchical extensions
type: research
status: stable
updated: 2026-12-19
semantic_relations:
  - type: relates
    links:
      - "[[knowledge_base/cognitive/hierarchical_models]]"
      - "[[knowledge_base/cognitive/hierarchical_inference]]"
---

# Hierarchical extensions

Run the two-level corridor example from the repository root.

```bash
cognitive hierarchical --steps 12 --decision-interval 5 --seed 7 --no-figures --output output/corridor
```

Open `output/corridor/hierarchy.json` and compare `decision_steps` with
`goals`. The upper controller chooses a goal at steps 0, 5 and 10. The last
interval lasts two steps. The nested `lower` record contains all twelve
actions. The separate `trajectory.json` and `trajectory.csv` files describe
the lower episode.

In Python, `cognitive.episodes.run_hierarchical_episode` takes a `Hierarchy`
and two `InferenceConfig` objects. Both require `policy_type="discrete"`.
Passing `policy_type="hierarchical"` to `InferenceConfig` raises `ValueError`.
The [episode runner](../../../code/tools/src/episodes.py) coordinates the
dispatchers through the [[../architectures/hierarchical|goal and observation mappings]].

For the broader theory, see [[knowledge_base/cognitive/hierarchical_models]]
and [[knowledge_base/cognitive/hierarchical_inference]].
