---
title: Cognitive package tools
type: documentation
status: stable
updated: 2026-12-19
---

# Cognitive package tools

The repository's `pyproject.toml` maps [this source tree](src/README.md) to
the importable `cognitive` package. Follow the
[development guide](../../docs/development/README.md) to prepare the locked
Python environment. The [API reference](../../docs/api/api_reference.md)
lists the public imports and runnable examples.

## First experiment

Run a discrete corridor episode and score the agent's estimates against the
simulated state after each observation.

```python
from cognitive import analyze_trajectory
from cognitive.settings import Settings
from cognitive.simulation import corridor_model, run_episode

config = Settings().inference_config(temporal_horizon=2)
run = run_episode(corridor_model(), config, steps=12, seed=7)
scores = analyze_trajectory(run)
assert scores["steps"] == 12
assert 0 <= scores["top_state_accuracy"] <= 1
```

## Choose a workflow

| Question | Python entry point | CLI |
|---|---|---|
| Which action sequences drive this decision? | `ActiveInferenceDispatcher.explain_policy` | `cognitive explain` |
| How did the agent respond over time? | `cognitive.simulation.run_episode` | `cognitive simulate` |
| How well did it track the world? | `cognitive.analyze_trajectory` | `cognitive inspect --diagnostics` |
| How can I explore several saved runs together? | `cognitive.write_report` | `cognitive report` |
| How do outcomes vary across a parameter grid? | `cognitive.sweeps.sweep` | `cognitive sweep` |
| How does calibration vary across a grid? | `sweep(..., diagnostics=True)` | `cognitive sweep --diagnostics` |
| How much does each value differ from a reference at the same seeds? | `cognitive.compare_sweep` | `cognitive compare` |

Use `cognitive.sweeps.sweep_model` with a fixed `process` to compare agents
with different assumptions about the same environment. The
[paired sweeps example](../../docs/api/api_reference.md#paired-sweeps)
compares sensor models by Brier score.

Use the [CLI reference](../../docs/cli/reference.md) to select models, seeds
and output paths. The [architecture guide](../../docs/architecture/README.md)
traces the data from each runner to saved recordings, figures and reports.
