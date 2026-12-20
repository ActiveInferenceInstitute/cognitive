---
title: Package source
type: documentation
status: stable
updated: 2026-12-19
---

# Package source

This directory is installed as `cognitive`. Import the documented symbols
from `cognitive` or its submodules. See the
[API reference](../../../docs/api/api_reference.md) for executable examples.

## From model to evidence

- `models/active_inference/` contains the discrete generative model,
  dispatcher, state lifecycle and homeostatic controllers. `planning.py`
  evaluates finite action sequences and builds `PolicyExplanation` objects.
- `settings.py` validates layered settings and constructs `InferenceConfig`.
  `simulation.py` runs the discrete loop. `episodes.py` composes two discrete
  controllers or advances a continuous agent from `Things.Continuous_Generic`.
- `sweeps.py` runs parameter grids, saves episode summaries and matches seeds
  for paired comparisons against a selected baseline. Both sweep runners can
  hold the process fixed and include scores from `analyze_trajectory` with
  `diagnostics=True`. Existing imports of the sweep runners and table helpers
  from `cognitive.simulation` still work.
- `recordings.py` validates saved episodes and recomputes their summaries.
  `_records.py` supplies JSON and array checks.
- `analysis/diagnostics.py` scores categorical beliefs, continuous estimates
  and changing goals. `analysis/report.py` combines validated recordings,
  scores and packaged browser assets into a single offline HTML file.
- `visualization/` draws model matrices, trajectories, sweep summaries and
  paired differences. `models/matrices/` provides matrix loading,
  initialization, operations and plot adapters. `utils/` contains probability
  helpers, node creation and knowledge graph visualization.

## Command line

`cli.py` defines the parser and routes each subcommand. `_commands.py`
handles settings, episodes, sweeps, inspection and plots. `_analysis_cli.py`
handles `explain` and `report`. `_sweep_cli.py` handles `compare`.
`benchmarks.py` serves both `cognitive benchmark` and `cognitive-benchmark`.

The [architecture guide](../../../docs/architecture/README.md) shows how the
modules exchange data. The [CLI reference](../../../docs/cli/reference.md)
describes options and output files.
