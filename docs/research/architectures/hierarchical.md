---
title: Hierarchical architecture
type: research
status: stable
updated: 2026-12-19
semantic_relations:
  - type: relates
    links:
      - "[[knowledge_base/cognitive/hierarchical_models]]"
      - "[[../active_inference/hierarchical]]"
---

# Hierarchical architecture

The corridor example uses two discrete dispatchers. The upper one chooses
a goal at each decision boundary. The lower one acts at every world step.

In `cognitive.episodes.corridor_hierarchy()`, an upper action selects a row of
`goal_preferences` as the lower model's observation preferences. One row
favors the left end of a four-cell corridor and the other favors the right
end. The lower controller carries its beliefs and physical state across goal
changes. At the end of each interval, `observation_map` converts the last
observed cell into a left or right observation for the upper controller.

See [[../active_inference/hierarchical|the episode command and saved decisions]],
[the implementation](../../../code/tools/src/episodes.py) and
[[knowledge_base/cognitive/hierarchical_models|the theory of hierarchical models]].
